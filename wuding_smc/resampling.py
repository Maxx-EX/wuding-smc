"""Resampling schemes and the ESS trigger (SPEC §2.5).

Normative points implemented here:

* systematic resampling is the default (one uniform offset, cumulative walk, O(N));
* multinomial exists only as a labeled ablation;
* the trigger is ESS < tau * N, with ESS computed in FP32 under the max-subtraction trick;
* weights are reset to uniform *in FP32* immediately after duplication, before the next
  propagation step — skipping the reset double-counts likelihood across resampling events;
* resampling never touches the KV cache here; cache duplication is the caller's job.
"""

from __future__ import annotations

import torch

from .utils import ess_from_logw

__all__ = ["systematic_resample", "multinomial_resample", "resample", "ess_from_logw",
           "resample_triggered"]


def systematic_resample(weights: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Systematic resampling: one uniform draw, evenly spaced positions, O(N).

    `weights` must be a non-normalized probability vector (it is normalized here).
    Returns an index tensor of the same length; duplicates are expected.
    """
    w = weights.float().flatten()
    if w.numel() == 0:
        raise ValueError("empty weight vector")
    if torch.any(w < 0):
        raise ValueError("weights must be non-negative")
    total = w.sum()
    if total <= 0 or not torch.isfinite(total):
        # degenerate: everything is equally impossible -> keep the pool as is
        return torch.arange(w.numel())
    w = w / total
    n = w.numel()
    if generator is None:
        u = torch.rand((), dtype=torch.float32)
    else:
        u = torch.rand((), dtype=torch.float32, generator=generator)
    positions = (u + torch.arange(n, dtype=torch.float32)) / n
    cumulative = torch.cumsum(w, dim=0)
    cumulative[-1] = 1.0  # guard against FP drift so the last position always resolves
    idx = torch.searchsorted(cumulative, positions, right=False)
    return idx.clamp_(0, n - 1).to(torch.long)


def multinomial_resample(weights: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Multinomial resampling — labeled ablation only (§2.5). Never mixed into systematic tables."""
    w = weights.float().flatten()
    total = w.sum()
    if total <= 0 or not torch.isfinite(total):
        return torch.arange(w.numel())
    w = w / total
    idx = torch.multinomial(w, num_samples=w.numel(), replacement=True, generator=generator)
    return idx.to(torch.long)


def resample(weights: torch.Tensor, method: str = "systematic",
             generator: torch.Generator | None = None) -> torch.Tensor:
    if method == "systematic":
        return systematic_resample(weights, generator)
    if method == "multinomial":
        return multinomial_resample(weights, generator)
    raise ValueError(f"unsupported resampling method {method!r}")


def resample_triggered(logw: torch.Tensor, tau: float, n_particles: int) -> bool:
    """§2.5 trigger: ESS < tau * N, with resampling unconditionally off at N = 1."""
    if n_particles <= 1:
        return False
    return bool(ess_from_logw(logw).item() < tau * n_particles)


def reset_log_weights(n_particles: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """w <- 1/N in log space, FP32: log w = -log N."""
    import math

    return torch.full((n_particles,), -math.log(n_particles), dtype=dtype)