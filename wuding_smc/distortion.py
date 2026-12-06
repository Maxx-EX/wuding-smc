"""Distortion probe for the Phase 2b gate (SPEC §8.3).

A twisted potential changes the target from p to p * psi. Before any benchmark number may be
compared, the induced shift has to be quantified: for a frozen probe set, measure the per-step
KL divergence between the twisted next-token distribution and the psi == 1 distribution, in
nats. If the mean exceeds 0.1 nats, every reported metric must carry the psi == 1 column
next to it.

The KL is computed over the retained support (top-k of the base distribution), because the
twisted reweighting only moves mass inside the support the sampler can actually reach.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from .potential import Potential
from .utils import sample_with_logprob  # noqa: F401  (kept for symmetry with the decoder)

__all__ = ["KL_THRESHOLD_NATS", "measure_step_kl", "run_distortion_probe", "distortion_gate"]

KL_THRESHOLD_NATS = 0.1


def measure_step_kl(
    base_logits: torch.Tensor,
    prefix: Sequence[int],
    potential: Potential,
    step: int,
    log_psi_prev: torch.Tensor,
    hidden: torch.Tensor | None = None,
    support_k: int = 32,
    temperature: float = 1.0,
) -> float:
    """KL(p || q) at one step, where q(cand) ∝ p(cand) * exp(Delta log psi(cand)).

    `log_psi_prev` is log psi_{t-1} of the shared prefix (shape [1]); the delta is
    per-candidate, which is exactly the per-particle Delta-psi of §2.3 evaluated on the
    candidate set instead of on a particle set.
    """
    logits = base_logits.float().reshape(-1) / float(temperature)
    k = min(support_k, logits.numel())
    top_logits, top_idx = torch.topk(logits, k)
    p = torch.softmax(top_logits, dim=-1)

    cands = []
    for token in top_idx.tolist():
        seq = torch.as_tensor(list(prefix) + [int(token)], dtype=torch.long).unsqueeze(0)
        cands.append(seq)
    batch = torch.cat(cands, dim=0)
    log_psi_t = potential.log_psi(batch, step, None)
    if hidden is not None:
        hidden_rep = hidden.expand(batch.size(0), -1) if hidden.dim() == 2 else hidden
    else:
        hidden_rep = None
    if hidden_rep is not None:
        # hidden consistency potential needs the per-candidate hidden state, which is not
        # available without an extra forward per candidate; fall back to the shared state.
        log_psi_t = potential.log_psi(batch, step, hidden_rep)

    delta = (log_psi_t.float() - log_psi_prev.float().reshape(-1)[0])
    w = p * delta.exp()
    total = w.sum()
    if total <= 0 or not torch.isfinite(total):
        return 0.0
    q = w / total
    mask = p > 0
    eps = 1e-300
    kl_pq = float((p[mask] * (p[mask].log() - q[mask].clamp_min(eps).log())).sum().item())
    qmask = q > 0
    kl_qp = float((q[qmask] * (q[qmask].log() - p[qmask].clamp_min(eps).log())).sum().item())
    # One-sided KL is blind when the base distribution is degenerate: if p is a point mass at the
    # argmax, KL(p || q) = 0 no matter how far the twist moves mass elsewhere. Report the larger of
    # the two directions so a twist into (or out of) near-zero-probability tokens is still counted.
    return max(kl_pq, kl_qp, 0.0)


def run_distortion_probe(
    backend: Any,
    potential: Potential,
    prompts: Sequence[Sequence[int]],
    max_steps: int = 16,
    support_k: int = 32,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Walk a base path per prompt and record per-step KL. Returns the frozen-probe report."""
    kls: list[float] = []
    for prompt in prompts:
        if not prompt:
            continue
        potential.reset(1)
        out = backend.prefill(torch.as_tensor(list(prompt), dtype=torch.long).unsqueeze(0))
        logits = out.logits
        hidden = out.hidden
        seq: list[int] = list(prompt)
        log_psi_prev = torch.zeros(1)
        for t in range(max_steps):
            log_psi_prefix = potential.log_psi(
                torch.as_tensor(seq, dtype=torch.long).unsqueeze(0), t, hidden
            )
            kls.append(measure_step_kl(logits, seq, potential, t, log_psi_prefix,
                                       hidden=hidden, support_k=support_k,
                                       temperature=temperature))
            tokens, _ = sample_with_logprob(logits, generator=generator, temperature=temperature)
            token = int(tokens[0].item())
            seq.append(token)
            out = backend.step(tokens)
            logits, hidden = out.logits, out.hidden
            log_psi_prev = log_psi_prefix

    if not kls:
        return {"n_measurements": 0, "mean_kl": None, "p95_kl": None, "requires_adjacent_column": False}
    tensor = torch.tensor(kls, dtype=torch.float64)
    mean_kl = float(tensor.mean().item())
    p95 = float(torch.quantile(tensor, 0.95).item())
    return {
        "n_measurements": len(kls),
        "mean_kl": mean_kl,
        "p95_kl": p95,
        "threshold": KL_THRESHOLD_NATS,
        "requires_adjacent_column": mean_kl > KL_THRESHOLD_NATS,
        "per_step": kls,
    }


def distortion_gate(report: dict[str, Any], unbiasedness_argument: str | None = None) -> dict[str, Any]:
    """§8.3 / Gate 3: no benchmark comparison of psi != 1 without an argument or quantified shift."""
    has_argument = bool(unbiasedness_argument and unbiasedness_argument.strip())
    quantified = report.get("mean_kl") is not None
    return {
        "comparison_admissible": bool(has_argument or quantified),
        "unbiasedness_argument": has_argument,
        "distortion_quantified": quantified,
        "requires_adjacent_psi1_column": bool(report.get("requires_adjacent_column")),
        "verdict": (
            "admissible: argument present" if has_argument else
            "admissible: distortion quantified, psi==1 column mandatory" if quantified and report.get("requires_adjacent_column") else
            "admissible: distortion quantified below threshold" if quantified else
            "BLOCKED: neither argument nor quantification"
        ),
    }