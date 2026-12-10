"""The SMC decoding loop (SPEC §2).

One class implements both layers of the stack:

* NQPD — psi == 1, weights track pure model likelihood, target stays exactly p;
* PRMC — psi != 1, per-particle Delta-psi correction, Phase 2b only.

The loop is written so the two configurations differ by exactly one object (the potential),
which is what makes the baseline/variant separation auditable rather than rhetorical.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from .config import DecodeSpec
from .diagnostics import Diagnostics, StepRecord
from .particles import ParticlePool
from .potential import IdentityPotential, Potential, build_potential, delta_log_psi
from .resampling import resample, reset_log_weights
from .router import GenerationRouter, RouterResult
from .utils import (gather_logprob, sample_uniform_support,
                    sample_with_logprob, set_seed)

__all__ = ["GenerationOutput", "SMCDecoder"]


@dataclass
class GenerationOutput:
    prompt_tokens: list[int]
    tokens: list[int]
    particle_tokens: torch.Tensor
    particle_lengths: torch.Tensor
    log_weights: torch.Tensor
    selected_index: int
    candidates: list[dict[str, Any]]
    finished: torch.Tensor
    diagnostics: Diagnostics
    verifier_scores: list[float] | None = None

    @property
    def n_particles(self) -> int:
        return int(self.particle_tokens.size(0))

    def particle_texts(self, decode_fn: Callable[[Sequence[int]], str]) -> list[str]:
        out = []
        for i in range(self.particle_tokens.size(0)):
            length = int(self.particle_lengths[i])
            out.append(decode_fn(self.particle_tokens[i, :length].tolist()))
        return out

    def text(self, decode_fn: Callable[[Sequence[int]], str]) -> str:
        return decode_fn(self.tokens)

    def for_json(self) -> dict[str, Any]:
        return {
            "prompt_tokens": list(self.prompt_tokens),
            "tokens": list(self.tokens),
            "selected_index": self.selected_index,
            "n_particles": self.n_particles,
            "diagnostics": self.diagnostics.summary(),
            "verifier_scores": self.verifier_scores,
        }


class SMCDecoder:
    """Ancestral SMC / twisted SMC decoder over a particle batch."""

    def __init__(
        self,
        backend: Any,
        spec: DecodeSpec,
        potential: Potential | None = None,
        router: GenerationRouter | None = None,
        decode_fn: Callable[[Sequence[int]], str] | None = None,
        generator: torch.Generator | None = None,
        record_snapshots: bool = True,
    ):
        self.backend = backend
        self.spec = spec
        self.potential = potential if potential is not None else self._default_potential(spec, decode_fn)
        if self.potential.kind != "identity" and spec.phase != "2b":
            raise ValueError("twisted potential requires phase 2b (§8.2)")
        self.router = router or GenerationRouter(mode=spec.router.mode, top_k=spec.router.top_k)
        self.decode_fn = decode_fn
        self.generator = generator
        self.record_snapshots = record_snapshots

    # -- construction helpers ---------------------------------------------------------
    @staticmethod
    def _default_potential(spec: DecodeSpec, decode_fn) -> Potential:
        if spec.potential.kind == "identity":
            return IdentityPotential()
        return build_potential(spec, decode_fn)

    # -- main loop --------------------------------------------------------------------
    def generate(self, prompt_tokens: Sequence[int], seed: int | None = None,
                 temperature: float | None = None,
                 max_new_tokens: int | None = None) -> GenerationOutput:
        spec = self.spec
        n = spec.n_particles
        temperature = spec.temperature if temperature is None else float(temperature)
        l_max = spec.max_new_tokens if max_new_tokens is None else int(max_new_tokens)

        gen = self.generator
        if gen is None:
            gen = set_seed(seed if seed is not None else 0)

        prompt = torch.as_tensor(list(prompt_tokens), dtype=torch.long)
        input_ids = prompt.unsqueeze(0).repeat(n, 1)
        out = self.backend.prefill(input_ids)
        logits, hidden = out.logits, out.hidden

        pool = ParticlePool(n, len(prompt_tokens) + l_max, pad_id=self._pad_id())
        pool.set_state(reset_log_weights(n), torch.zeros(n, dtype=torch.bool),
                       torch.zeros(n, dtype=torch.float32), hidden)
        diag = Diagnostics(n_particles=n, tau=spec.ess_tau,
                           prompt_forward_tokens=n * len(prompt_tokens))
        self.potential.reset(n)

        lengths = torch.full((n,), -1, dtype=torch.long)   # first EOS position, -1 = never
        finished = torch.zeros(n, dtype=torch.bool)
        # Distinct-prefix count, carried forward as bytes. Rebuilding `tuple(row.tolist())` for
        # the whole (N, t) prefix matrix every step costs O(N*t) host transfers per step — i.e.
        # O(N*t^2) per run — and profiled as the largest non-model cost at 64 particles.
        prefix_ids: list[bytes] = [b""] * n
        logw = pool.log_weights
        log_psi_prev = pool.log_psi_prev

        for t in range(l_max):
            step_start = time.perf_counter()
            active = int((~finished).sum().item())

            tokens, lp_target, lp_proposal = self._sample_step(logits, spec, temperature, gen)
            if finished.any():
                tokens = torch.where(finished, torch.full_like(tokens, self._pad_id()), tokens)
                lp_target = torch.where(finished, torch.zeros_like(lp_target), lp_target)
                lp_proposal = torch.where(finished, torch.zeros_like(lp_proposal), lp_proposal)
            # §2.1 literal: increment = log p. §2.2 proper: increment = log p - log q.
            lp = lp_target if spec.weight_mode == "likelihood" else (lp_target - lp_proposal)

            pool.append(t, tokens)
            seqs = pool.tokens[:, : t + 1]

            # --- potential (identity in phases 1 and 2a) -------------------------------
            log_psi_t = self.potential.log_psi(seqs, t, hidden)
            dlog_psi = delta_log_psi(log_psi_t, log_psi_prev, spec.potential.delta_clip)
            logw = logw + lp + dlog_psi
            log_psi_prev = log_psi_t.float()

            # --- termination bookkeeping ---------------------------------------------
            if spec.stop_on_eos and self._eos_id() is not None:
                just_finished = (~finished) & (tokens == self._eos_id())
                if just_finished.any():
                    lengths = torch.where(just_finished, torch.full_like(lengths, t), lengths)
                finished = finished | just_finished

            # --- weights, ESS and diagnostics, one pass ---------------------------------
            # ESS = 1/sum(w^2) on the normalized weights is the same quantity as
            # exp(2*lse(logw) - lse(2*logw)), but it reuses the single softmax this step already
            # needs for resampling and for the max-weight report, instead of three exp passes.
            w_norm = torch.softmax(logw, dim=0)
            ess_value = float(1.0 / w_norm.pow(2).sum().clamp_min(1e-30).item())
            best_index = int(torch.argmax(w_norm).item())
            max_weight = float(w_norm.max().item())
            # Captured while `tokens` is still in the pre-resample frame; see the streaming use.
            best_token = int(tokens[best_index].item())

            token_list = tokens.tolist()
            prefix_ids = [prev + tok.to_bytes(4, "little")
                          for prev, tok in zip(prefix_ids, token_list)]
            distinct = len(set(prefix_ids))

            all_done = bool(finished.all().item())
            terminal = all_done or (t == l_max - 1)

            # --- resampling (§2.5) ----------------------------------------------------
            do_resample = (
                spec.resampling_active
                and not terminal
                and ess_value < spec.ess_tau * n
            )
            if do_resample:
                order = resample(w_norm, method=spec.resample_method, generator=gen)
                prefix_ids = [prefix_ids[i] for i in order.tolist()]
                self.backend.reorder(order)
                pool.reorder(order)
                self.potential.on_resample(order)
                # The token that was just appended belongs to the *pre-resample* particle, so
                # it has to follow its ancestor into the new slot; otherwise the next step
                # feeds one particle's token into another particle's cache.
                tokens = tokens.index_select(0, order)
                if hidden is not None:
                    hidden = hidden.index_select(0, order)
                finished = pool.finished
                lengths = lengths.index_select(0, order)
                logw = reset_log_weights(n)
                log_psi_prev = pool.log_psi_prev
                pool.set_state(logw, finished, log_psi_prev, hidden)
            else:
                pool.set_state(logw, finished, log_psi_prev, hidden)

            if spec.streaming.enabled:
                # `best_index` indexes the pre-resample frame; after `tokens.index_select(order)`
                # that slot belongs to a different particle, so the token was captured above,
                # before the reorder. Reading it here was an off-by-one-ancestor bug that fed the
                # output-lock divergence statistic a token from the wrong particle.
                diag.stream_tokens.append(best_token)

            diag.steps.append(
                StepRecord(
                    t=t,
                    ess=ess_value,
                    resampled=do_resample,
                    n_active=active,
                    best_index=best_index,
                    n_distinct_prefixes=distinct,
                    max_weight=max_weight,
                    delta_psi_max=float(dlog_psi.exp().max().item()),
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )
            )
            diag.generated_forward_tokens += active
            kv = getattr(self.backend, "kv_bytes", None)
            if callable(kv):
                diag.kv_bytes_peak = max(diag.kv_bytes_peak, int(kv()))
            if self.record_snapshots:
                pool.snapshot(t)
            if terminal:
                break
            if not all_done:
                out = self.backend.step(tokens)
                logits, hidden = out.logits, out.hidden

        # -- final selection (§9.4) ----------------------------------------------------
        steps_done = len(diag.steps)
        particle_tokens = pool.tokens[:, :steps_done].clone()
        particle_lengths = self._resolve_lengths(lengths, finished, steps_done)
        result: RouterResult = self.router.select(particle_tokens, logw, particle_lengths, gen)

        selected_tokens = list(result.tokens)
        if spec.streaming.enabled and spec.streaming.policy == "output_lock":
            # §4.2 output lock: the emitted prefix is committed context and is what the
            # caller sees; the divergence diagnostic then measures how often the committed
            # token disagreed with the live max-weight particle.
            committed = list(diag.stream_tokens)
            diag.lock_deviation = sum(
                1 for a, b in zip(committed, selected_tokens) if a != b
            )
            selected_tokens = committed
        diag.selected_tokens = selected_tokens

        return GenerationOutput(
            prompt_tokens=list(prompt_tokens),
            tokens=selected_tokens,
            particle_tokens=particle_tokens,
            particle_lengths=particle_lengths,
            log_weights=logw.detach().clone(),
            selected_index=result.index,
            candidates=result.candidates,
            finished=finished.detach().clone(),
            diagnostics=diag,
        )

    # -- helpers ----------------------------------------------------------------------
    def _sample_step(self, logits: torch.Tensor, spec: DecodeSpec, temperature: float,
                     gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One SMC step: returns (tokens, log p under the model, log q under the proposal)."""
        if spec.proposal == "model":
            tokens, lp_target = sample_with_logprob(
                logits, generator=gen, temperature=temperature,
                top_k=spec.top_k, top_p=spec.top_p,
            )
            return tokens, lp_target, lp_target
        tokens, log_q = sample_uniform_support(
            logits, generator=gen, top_k=spec.top_k, top_p=spec.top_p
        )
        lp_target = gather_logprob(logits, tokens, temperature=temperature,
                                   top_k=spec.top_k, top_p=spec.top_p)
        return tokens, lp_target, log_q

    def _resolve_lengths(self, lengths: torch.Tensor, finished: torch.Tensor,
                         steps_done: int) -> torch.Tensor:
        """Per-particle committed length: stop at the first EOS, otherwise the full run."""
        out = torch.full((lengths.numel(),), steps_done, dtype=torch.long)
        has_eos = lengths >= 0
        if has_eos.any():
            out[has_eos] = lengths[has_eos] + 1   # include the emitted EOS token
        return out

    def _eos_id(self) -> int | None:
        return getattr(self.backend, "eos_token_id", None)

    def _pad_id(self) -> int:
        pad = getattr(self.backend, "pad_token_id", None)
        if pad is None:
            pad = self._eos_id()
        return 0 if pad is None else int(pad)