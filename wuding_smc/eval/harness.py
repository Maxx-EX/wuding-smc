"""Benchmark orchestration (SPEC §5, §8, §12.5).

Runs the mandatory baseline suite next to the SMC configurations, keeps the compute accounting
that makes the comparison admissible, and emits a table whose header carries the config
revision hashes. Nothing here is allowed to silently sample down a dataset: `limit` is a
parameter that ends up printed in the footer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from ..baselines import beam_search, greedy_decode, self_consistency
from ..config import ConfigRegistry, DecodeSpec
from ..decoder import SMCDecoder
from ..diagnostics import Diagnostics, gate1_machine_dynamics
from ..metrics import (
    answers_match,
    bootstrap_ci,
    compute_match,
    extract_answer,
    majority_vote,
    pass_at_k,
)
from ..router import GenerationRouter
from ..utils import mean_std
from ..verifier import TrajectoryVerifier, rank_and_select
from .tables import ResultsTable

__all__ = ["ItemResult", "BenchmarkReport", "run_benchmark"]


@dataclass
class ItemResult:
    item_id: str
    method: str
    seed: int
    prediction: str | None
    gold: str | None
    correct: bool
    forward_tokens: int
    text: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)
    vote_prediction: str | None = None
    vote_correct: bool | None = None


@dataclass
class BenchmarkReport:
    rows: list[ItemResult]
    diagnostics: list[dict[str, Any]]
    methods: list[str]
    seeds: list[int]
    n_items: int
    l_max: int
    n_particles: int
    temperature: float
    registry: ConfigRegistry
    notes: list[str] = field(default_factory=list)

    # -- aggregation ------------------------------------------------------------------
    def accuracy_by_method(self) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        for method in self.methods:
            per_seed = []
            for seed in self.seeds:
                rows = [r for r in self.rows if r.method == method and r.seed == seed]
                if rows:
                    per_seed.append(sum(r.correct for r in rows) / len(rows))
            out[method] = mean_std(per_seed) if per_seed else (float("nan"), float("nan"))
        return out

    def vote_accuracy_by_method(self) -> dict[str, tuple[float, float]]:
        """Aggregated (vote) accuracy — the SMC-vote vs self-consistency comparison of Gate 2."""
        out: dict[str, tuple[float, float]] = {}
        for method in self.methods:
            per_seed = []
            for seed in self.seeds:
                rows = [r for r in self.rows if r.method == method and r.seed == seed
                        and r.vote_correct is not None]
                if rows:
                    per_seed.append(sum(bool(r.vote_correct) for r in rows) / len(rows))
            out[method] = mean_std(per_seed) if per_seed else (float("nan"), float("nan"))
        return out

    def bootstrap_by_method(self, n_boot: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
        """Item-level bootstrap CI of the vote accuracy — the number Gate 2 should be read against."""
        out: dict[str, dict[str, Any]] = {}
        for method in self.methods:
            rows = [r for r in self.rows if r.method == method and r.vote_correct is not None]
            if not rows:
                continue
            out[method] = bootstrap_ci([bool(r.vote_correct) for r in rows], n_boot=n_boot, seed=seed)
        return out

    def forward_tokens_by_method(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for method in self.methods:
            totals = [r.forward_tokens for r in self.rows if r.method == method]
            if not totals:
                continue
            tensor = torch.tensor(totals, dtype=torch.float64)
            out[method] = {
                "mean": float(tensor.mean()),
                "median": float(tensor.median()),
                "p05": float(torch.quantile(tensor, 0.05)),
                "p95": float(torch.quantile(tensor, 0.95)),
            }
        return out

    def gate1(self) -> list[dict[str, Any]]:
        out = []
        for d in self.diagnostics:
            diag = Diagnostics(n_particles=d["n_particles"], tau=d["tau"], steps=[])
            from ..diagnostics import StepRecord

            for s in d["steps"]:
                diag.steps.append(StepRecord(**s))
            out.append(gate1_machine_dynamics(diag))
        return out

    def compute_matching(self, left: str, right: str, tol: float = 0.10) -> dict[str, Any]:
        tokens = self.forward_tokens_by_method()
        if left not in tokens or right not in tokens:
            return {"matched": False, "reason": "missing method"}
        return compute_match(tokens[left]["mean"], tokens[right]["mean"], tol)

    # -- table ------------------------------------------------------------------------
    def to_table(self, title: str = "Phase 1/2a results", status: str = "internal") -> ResultsTable:
        acc = self.accuracy_by_method()
        vote_acc = self.vote_accuracy_by_method()
        tokens = self.forward_tokens_by_method()
        rows = []
        for method in self.methods:
            mean, std = acc[method]
            vmean, vstd = vote_acc.get(method, (float("nan"), float("nan")))
            tok = tokens.get(method, {})
            rows.append([
                method,
                f"{mean * 100:.2f} ± {std * 100:.2f}" if mean == mean else "n/a",
                f"{vmean * 100:.2f} ± {vstd * 100:.2f}" if vmean == vmean else "n/a",
                f"{tok.get('mean', float('nan')):.0f}",
                f"{tok.get('median', float('nan')):.0f}",
            ])
        header = self.registry.header(seeds=len(self.seeds), temperature=self.temperature,
                                      l_max=self.l_max, n_particles=self.n_particles)
        footer = [
            f"actual forward tokens: configuration mean ± per-item p05–p95 (see JSON for full distribution)",
            f"dataset: {self.notes[0] if self.notes else 'unspecified'}",
            f"seeds: {self.seeds}",
        ]
        smc_runs = [d for d in self.diagnostics if d.get("n_particles", 1) > 1]
        if smc_runs:
            rates = [d["trigger_rate"] for d in smc_runs]
            ess = [d["ess_min"] for d in smc_runs]
            footer.append(
                f"SMC dynamics over {len(smc_runs)} runs: trigger rate "
                f"{min(rates):.3f}–{max(rates):.3f} (criterion [0.05, 0.50]), "
                f"min ESS {min(ess):.2f}/{self.n_particles} (criterion <{self.n_particles / 2:.1f} then recover)"
            )
        return ResultsTable(
            title=title,
            columns=[
                "method",
                "pass@1 % selected (§5.4 layer 1)",
                "pass@1 % vote (§5.4 layer 2)",
                "fwd tokens mean",
                "fwd tokens median",
            ],
            rows=rows, header=header, footer=footer, status=status, notes=self.notes,
        )


def _particle_text(output, decode_fn) -> list[str]:
    texts = []
    for i in range(output.particle_tokens.size(0)):
        length = int(output.particle_lengths[i])
        texts.append(decode_fn(output.particle_tokens[i, :length].tolist()))
    return texts


def run_benchmark(
    registry: ConfigRegistry,
    make_backend: Callable[[], Any],
    decode_fn: Callable[[Sequence[int]], str],
    encode_fn: Callable[[str], Sequence[int]],
    items: Sequence[dict[str, Any]],
    methods: Sequence[str] = ("smc", "sc", "greedy", "beam", "n1"),
    seeds: Sequence[int] | None = None,
    l_max: int | None = None,
    n_particles: int | None = None,
    temperature: float | None = None,
    verifier: TrajectoryVerifier | None = None,
    dataset_label: str = "unspecified",
    progress: Callable[[str], None] | None = None,
) -> BenchmarkReport:
    spec = registry.decoding
    seeds = list(seeds if seeds is not None else registry.reduced_seeds)
    l_max = l_max or spec.max_new_tokens
    n_particles = n_particles or spec.n_particles
    temperature = temperature if temperature is not None else spec.temperature
    eos_id = getattr(make_backend(), "eos_token_id", None)

    rows: list[ItemResult] = []
    diagnostics: list[dict[str, Any]] = []

    for item in items:
        prompt_text = item.get("question") or item.get("prompt") or ""
        gold = item.get("answer")
        prompt_ids = list(encode_fn(prompt_text))
        for seed in seeds:
            for method in methods:
                if progress:
                    progress(f"{item.get('id','?')} · {method} · seed {seed}")
                text, pred, fwd = "", None, 0
                vote_pred, vote_ok = None, None
                if method == "smc":
                    decoder = SMCDecoder(make_backend(), spec.replace(n_particles=n_particles),
                                         decode_fn=decode_fn)
                    out = decoder.generate(prompt_ids, seed=seed, temperature=temperature,
                                           max_new_tokens=l_max)
                    texts = _particle_text(out, decode_fn)
                    if verifier is not None:
                        scores = [verifier.score(t).score for t in texts]
                        idx = rank_and_select(scores, out.log_weights)
                        out.verifier_scores = scores
                    else:
                        idx = out.selected_index
                    text = texts[idx] if texts else ""
                    pred = extract_answer(text)
                    fwd = out.diagnostics.generated_forward_tokens + out.diagnostics.prompt_forward_tokens
                    vote = majority_vote([extract_answer(t) for t in texts])
                    diag = out.diagnostics.summary()
                    diag.update({"item": item.get("id"), "seed": seed,
                                 "n_particles": out.n_particles, "tau": spec.ess_tau,
                                 "steps": [s.__dict__ for s in out.diagnostics.steps],
                                 "smc_vote": vote})
                    diagnostics.append(diag)
                    correct = answers_match(pred, gold)
                    vote_pred = vote
                    vote_ok = answers_match(vote, gold)
                elif method == "sc":
                    res = self_consistency(make_backend, prompt_ids, n_samples=n_particles,
                                           temperature=temperature, max_new_tokens=l_max,
                                           eos_token_id=eos_id, seed=seed, decode_fn=decode_fn)
                    text = res["samples"][0] if res["samples"] else ""
                    pred = res["vote"]
                    fwd = res["forward_tokens"]
                    correct = answers_match(pred, gold)
                    vote_pred, vote_ok = pred, correct
                elif method == "greedy":
                    res = greedy_decode(make_backend, prompt_ids, max_new_tokens=l_max,
                                        eos_token_id=eos_id, decode_fn=decode_fn)
                    text, pred, fwd = res["text"], extract_answer(res["text"]), res["forward_tokens"]
                    correct = answers_match(pred, gold)
                    vote_pred, vote_ok = pred, correct
                elif method == "beam":
                    res = beam_search(make_backend, prompt_ids, beam_width=n_particles,
                                      max_new_tokens=l_max, eos_token_id=eos_id,
                                      decode_fn=decode_fn)
                    text, pred, fwd = res["text"], extract_answer(res["text"]), res["forward_tokens"]
                    correct = answers_match(pred, gold)
                    vote_pred, vote_ok = pred, correct
                elif method == "n1":
                    decoder = SMCDecoder(make_backend(), spec.replace(n_particles=1),
                                         decode_fn=decode_fn)
                    out = decoder.generate(prompt_ids, seed=seed, temperature=temperature,
                                           max_new_tokens=l_max)
                    text = decode_fn(out.tokens)
                    pred = extract_answer(text)
                    fwd = out.diagnostics.generated_forward_tokens + out.diagnostics.prompt_forward_tokens
                    diag = out.diagnostics.summary()
                    diag.update({"item": item.get("id"), "seed": seed,
                                 "n_particles": 1, "tau": spec.ess_tau,
                                 "steps": [s.__dict__ for s in out.diagnostics.steps],
                                 "smc_vote": pred})
                    diagnostics.append(diag)
                    correct = answers_match(pred, gold)
                    vote_pred, vote_ok = pred, correct
                else:
                    raise ValueError(f"unknown method {method!r}")

                rows.append(ItemResult(
                    item_id=str(item.get("id")), method=method, seed=int(seed),
                    prediction=pred, gold=gold, correct=bool(correct),
                    forward_tokens=int(fwd), text=text,
                    vote_prediction=vote_pred, vote_correct=vote_ok,
                ))

    notes = [f"dataset: {dataset_label}", f"items: {len(items)}", f"seeds: {seeds}"]
    return BenchmarkReport(rows=rows, diagnostics=diagnostics, methods=list(methods),
                           seeds=seeds, n_items=len(items), l_max=l_max,
                           n_particles=n_particles, temperature=temperature,
                           registry=registry, notes=notes)