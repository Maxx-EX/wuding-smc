"""Deterministic and independent baselines (SPEC §5.2).

Mandatory suite:

* Self-Consistency — N independent samples + majority vote; the direct control for any
  reasoning claim. Matched N, matched token budget, matched temperature.
* N = 1 SMC — resampling disabled unconditionally, degenerates to pure ancestral sampling.
* Beam Search — beam width = particle count N; deterministic control.
* Greedy — single-path deterministic lower bound.

Each baseline reports its own forward-token total, because §5.3 forbids "equal N" reasoning
without the actual compute accounting.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch

from .config import DecodeSpec
from .decoder import SMCDecoder
from .metrics import extract_answer, majority_vote
from .utils import sample_with_logprob, set_seed

__all__ = ["greedy_decode", "beam_search", "sample_once", "self_consistency", "ancestral_n1"]

MakeBackend = Callable[[], Any]


# --------------------------------------------------------------------------------------
# greedy
# --------------------------------------------------------------------------------------
def greedy_decode(
    make_backend: MakeBackend,
    prompt_tokens: Sequence[int],
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[str, Any]:
    backend = make_backend()
    prompt = torch.as_tensor(list(prompt_tokens), dtype=torch.long).unsqueeze(0)
    out = backend.prefill(prompt)
    logits = out.logits.float()
    tokens: list[int] = []
    total_logprob = 0.0
    forward_tokens = len(prompt_tokens)
    for _ in range(max_new_tokens):
        logprobs = torch.log_softmax(logits, dim=-1)[0]
        tok = int(torch.argmax(logprobs).item())
        total_logprob += float(logprobs[tok].item())
        tokens.append(tok)
        forward_tokens += 1
        if eos_token_id is not None and tok == eos_token_id:
            break
        out = backend.step(torch.tensor([tok], dtype=torch.long))
        logits = out.logits.float()
    return {
        "tokens": tokens,
        "logprob": total_logprob,
        "forward_tokens": forward_tokens,
        "text": decode_fn(tokens) if decode_fn else None,
    }


# --------------------------------------------------------------------------------------
# beam search
# --------------------------------------------------------------------------------------
def beam_search(
    make_backend: MakeBackend,
    prompt_tokens: Sequence[int],
    beam_width: int = 8,
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    length_penalty: float = 0.0,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[str, Any]:
    """Deterministic beam search with beam width N — the §5.2 deterministic control.

    Finished beams are set aside with the score they had at EOS; live beams keep expanding.
    Ties are broken deterministically by index order, so the baseline is reproducible.
    """
    B = max(1, int(beam_width))
    backend = make_backend()
    prompt = torch.as_tensor(list(prompt_tokens), dtype=torch.long)
    out = backend.prefill(prompt.unsqueeze(0).repeat(B, 1))
    logits = out.logits.float()
    scores = torch.full((B,), float("-inf"))
    scores[0] = 0.0
    histories: list[list[int]] = [[] for _ in range(B)]
    finished: list[tuple[float, list[int]]] = []
    forward_tokens = len(prompt_tokens) * B

    def _norm(score: float, length: int) -> float:
        if length_penalty == 0.0:
            return score
        return score / max(1, length) ** length_penalty

    for _ in range(max_new_tokens):
        logprobs = torch.log_softmax(logits, dim=-1)
        cand = scores.unsqueeze(1) + logprobs
        flat = cand.reshape(-1)
        vocab = logprobs.size(1)
        k = min(B, flat.numel())
        topv, topi = torch.topk(flat, k)
        if not torch.isfinite(topv).any():
            break
        parent = torch.div(topi, vocab, rounding_mode="floor")
        token = topi % vocab

        backend.reorder(parent)
        forward_tokens += B
        new_scores = topv.clone()
        new_histories: list[list[int]] = []
        for j in range(k):
            hist = histories[int(parent[j].item())] + [int(token[j].item())]
            new_histories.append(hist)
            if eos_token_id is not None and hist[-1] == eos_token_id:
                finished.append((_norm(float(new_scores[j].item()), len(hist)), hist[:-1]))
                new_scores[j] = float("-inf")

        scores = torch.cat([new_scores, torch.full((B - k,), float("-inf"))]) if k < B else new_scores
        histories = new_histories + [[] for _ in range(B - k)]
        if not torch.isfinite(scores).any():
            break
        out = backend.step(token)
        logits = out.logits.float()
        if out.logits.size(0) < B:  # pragma: no cover - defensive
            logits = torch.cat([logits, logits[-1:].repeat(B - logits.size(0), 1)], dim=0)

    if finished:
        best_score, best_hist = max(finished, key=lambda item: (item[0], -len(item[1])))
    else:
        live = [(float(scores[i].item()), histories[i]) for i in range(len(histories)) if math.isfinite(float(scores[i].item()))]
        if not live:
            best_score, best_hist = 0.0, []
        else:
            best_score, best_hist = max(live, key=lambda item: (item[0], -len(item[1])))

    return {
        "tokens": best_hist,
        "score": best_score,
        "forward_tokens": forward_tokens,
        "text": decode_fn(best_hist) if decode_fn else None,
        "n_finished_beams": len(finished),
    }


# --------------------------------------------------------------------------------------
# single ancestral sample
# --------------------------------------------------------------------------------------
def sample_once(
    make_backend: MakeBackend,
    prompt_tokens: Sequence[int],
    temperature: float = 1.0,
    max_new_tokens: int = 128,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[str, Any]:
    if generator is None:
        generator = set_seed(0)
    backend = make_backend()
    prompt = torch.as_tensor(list(prompt_tokens), dtype=torch.long).unsqueeze(0)
    out = backend.prefill(prompt)
    logits = out.logits
    tokens: list[int] = []
    total_logprob = 0.0
    forward_tokens = len(prompt_tokens)
    for _ in range(max_new_tokens):
        tok, lp = sample_with_logprob(logits, generator=generator, temperature=temperature,
                                      top_k=top_k, top_p=top_p)
        token = int(tok[0].item())
        total_logprob += float(lp[0].item())
        tokens.append(token)
        forward_tokens += 1
        if eos_token_id is not None and token == eos_token_id:
            break
        out = backend.step(tok)
        logits = out.logits
    return {
        "tokens": tokens,
        "logprob": total_logprob,
        "forward_tokens": forward_tokens,
        "text": decode_fn(tokens) if decode_fn else None,
    }


# --------------------------------------------------------------------------------------
# Self-Consistency (the non-optional control, §5.2 / §8.1)
# --------------------------------------------------------------------------------------
def self_consistency(
    make_backend: MakeBackend,
    prompt_tokens: Sequence[int],
    n_samples: int = 8,
    temperature: float = 1.0,
    max_new_tokens: int = 128,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    seed: int = 0,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[str, Any]:
    """N *independent* samples, each run to EOS or L_max, then majority vote.

    These are samples, not particles: no propagation, no resampling, no weight. Deliberately
    kept in its own function so the two objects can never be conflated in a log.
    """
    samples: list[str] = []
    answers: list[str | None] = []
    forward_tokens = 0
    for i in range(n_samples):
        gen = set_seed(seed * 100003 + i)
        sample = sample_once(
            make_backend, prompt_tokens, temperature=temperature,
            max_new_tokens=max_new_tokens, top_k=top_k, top_p=top_p,
            eos_token_id=eos_token_id, generator=gen, decode_fn=decode_fn,
        )
        forward_tokens += sample["forward_tokens"]
        samples.append(sample["text"] or "")
        answers.append(extract_answer(samples[-1]))
    vote = majority_vote(answers)
    return {
        "samples": samples,
        "answers": answers,
        "vote": vote,
        "forward_tokens": forward_tokens,
        "confidence": (max([answers.count(a) for a in answers if a is not None], default=0) / n_samples)
        if n_samples else 0.0,
    }


# --------------------------------------------------------------------------------------
# N = 1 ancestral SMC (separates particle-count gain from SMC-mechanism gain)
# --------------------------------------------------------------------------------------
def ancestral_n1(
    backend: Any,
    spec: DecodeSpec,
    prompt_tokens: Sequence[int],
    seed: int = 0,
    temperature: float | None = None,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
):
    n1 = spec.replace(n_particles=1)
    if n1.resampling_active:  # pragma: no cover - guarded by validate()
        raise AssertionError("resampling must be disabled at N=1 (§5.2)")
    decoder = SMCDecoder(backend, n1, decode_fn=decode_fn)
    return decoder.generate(prompt_tokens, seed=seed, temperature=temperature)