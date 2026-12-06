"""Numerical + statistical helpers.

Design rules encoded here (SPEC §2.4):
  * sampling and log-probability recomputation happen in FP32,
  * cumulative log-weights and ESS are FP32 storage,
  * all probability handling uses a max-subtracted form so long sequences cannot overflow.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

__all__ = [
    "set_seed",
    "short_sha",
    "sample_with_logprob",
    "sample_uniform_support",
    "gather_logprob",
    "retained_support_mask",
    "ess_from_logw",
    "normalized_weights",
    "wilson_interval",
    "mean_std",
    "clamp_log_delta",
]


# --------------------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> torch.Generator:
    """Seed every RNG used by a trial and return a dedicated torch.Generator.

    The generator is created per trial (seeds.yaml: torch_generator=per_trial) so that
    kernel-level global RNG calls elsewhere cannot shift a run's samples.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def short_sha(path: str | Path, n: int = 12) -> str:
    """Short content hash used as the config revision id in results tables (§9.5)."""
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return h[:n]


# --------------------------------------------------------------------------------------
# sampling over the retained support (§2.4)
# --------------------------------------------------------------------------------------
def retained_support_mask(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Boolean mask of the retained support: top-k set, nucleus, or full vocabulary.

    One code path covers all three configurations, which is exactly the §2.4 requirement
    that a top-k-only implementation would silently violate under pure temperature or
    nucleus sampling.
    """
    n, vocab = logits.shape
    mask = torch.ones_like(logits, dtype=torch.bool)
    if top_k is not None and 0 < top_k < vocab:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        mask &= logits >= kth
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        # keep the smallest prefix whose mass reaches top_p, always keeping the top token
        remove = cumulative - probs > top_p
        remove[:, 1:] = remove[:, 1:].clone()
        remove[:, 0] = False
        sorted_mask = ~remove
        nucleus = torch.zeros_like(mask)
        nucleus.scatter_(1, sorted_idx, sorted_mask)
        mask &= nucleus
    # a row must never be fully masked
    empty = ~mask.any(dim=-1)
    if empty.any():
        mask[empty, 0] = True
    return mask


def sample_with_logprob(
    logits: torch.Tensor,
    generator: torch.Generator | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one token per row and return (tokens int64 [N], log-prob fp32 [N]).

    The incoming logits may be FP16; they are cast to FP32 first and the log-probability
    is recomputed in FP32 over the retained support, as §2.4 demands.
    """
    logits = logits.float()
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = logits / float(temperature)
    mask = retained_support_mask(scaled, top_k=top_k, top_p=top_p)
    masked = scaled.masked_fill(~mask, float("-inf"))
    logprobs = torch.log_softmax(masked, dim=-1)  # FP32 over retained support
    probs = logprobs.exp()
    tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    lp = logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return tokens, lp


# --------------------------------------------------------------------------------------
# weights and ESS (§2.5)
# --------------------------------------------------------------------------------------
def sample_uniform_support(
    logits: torch.Tensor,
    generator: torch.Generator | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample uniformly inside the retained support; returns (tokens, log q per row).

    This is the proposal used by the unbiasedness audit: with q uniform over a support of size
    k, the importance weight p/q is analytic, which is what lets the exact-distribution tests
    separate "the weighting code is right" from "the default configuration tilts the target".
    """
    logits = logits.float()
    mask = retained_support_mask(logits, top_k=top_k, top_p=top_p)
    k = mask.sum(dim=-1).float()
    uniform_logits = torch.where(mask, torch.zeros_like(logits), torch.full_like(logits, -1e9))
    probs = torch.softmax(uniform_logits, dim=-1)
    tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    log_q = -torch.log(k)
    return tokens, log_q


def gather_logprob(logits: torch.Tensor, tokens: torch.Tensor,
                   temperature: float = 1.0,
                   top_k: int | None = None,
                   top_p: float | None = None) -> torch.Tensor:
    """FP32 log-probability of already-sampled tokens over the retained support (§2.4)."""
    logits = logits.float() / float(temperature)
    mask = retained_support_mask(logits, top_k=top_k, top_p=top_p)
    masked = logits.masked_fill(~mask, float("-inf"))
    logprobs = torch.log_softmax(masked, dim=-1)
    return logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def normalized_weights(logw: torch.Tensor) -> torch.Tensor:
    """FP32 normalized weights from log-weights, max-subtracted for stability."""
    logw = logw.float()
    shifted = logw - logw.max()
    w = shifted.exp()
    return w / w.sum()


def ess_from_logw(logw: torch.Tensor) -> torch.Tensor:
    """ESS = (sum w)^2 / sum w^2, computed in FP32 with the max-subtraction trick."""
    w = normalized_weights(logw)
    return (w.sum() ** 2) / (w**2).sum()


def clamp_log_delta(log_delta: torch.Tensor, clip: float | None) -> torch.Tensor:
    """Symmetric clip of a per-particle log Delta-psi (§2.3 numerical control)."""
    if clip is None or clip <= 0:
        return log_delta
    return torch.clamp(log_delta, min=-float(clip), max=float(clip))


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval — used for accuracy reporting and the §5.6 CI rule."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Sample mean and sample standard deviation (ddof=1 when n > 1)."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return (mean, std)


def percentile_summary(values: Iterable[float], qs: Sequence[float] = (5, 50, 95)) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {}
    return {f"p{int(q)}": float(np.percentile(arr, q)) for q in qs}