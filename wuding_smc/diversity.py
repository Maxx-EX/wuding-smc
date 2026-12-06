"""Diversity metrics and the post-hoc diversity filter (SPEC §3).

Three clean routes exist for diversity control; only the first is implemented, because it is
the only one that leaves the target distribution untouched:

1. post-hoc filter — weights strictly follow p, the metric only filters candidate
   trajectories, target stays unbiased (default OFF; enabling yields the labeled
   "nqpd+diversity" variant);
2. proposal modification — documented, not prioritised (weak gain, needs analytic q);
3. twisted potential embedding — Phase 3, gated by §8.3.

The metric is fixed per experiment and never mixed (§3.4).
"""

from __future__ import annotations

from typing import Sequence

import torch

__all__ = [
    "ngram_set",
    "jaccard_similarity",
    "inter_particle_diversity",
    "DiversityFilter",
    "hidden_cosine_similarity",
]


def ngram_set(tokens: Sequence[int], n: int = 3) -> set[tuple[int, ...]]:
    if n <= 0:
        raise ValueError("n must be >= 1")
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(a: Sequence[int], b: Sequence[int], n: int = 3) -> float:
    sa, sb = ngram_set(a, n), ngram_set(b, n)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    if not union:
        return 1.0
    return len(sa & sb) / len(union)


def hidden_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    if a.numel() == 0 or b.numel() == 0:
        return 0.0
    denom = a.norm() * b.norm()
    if denom == 0:
        return 0.0
    return float((a @ b / denom).clamp(-1.0, 1.0).item())


def inter_particle_diversity(seqs: Sequence[Sequence[int]], n: int = 3) -> float:
    """1 - mean pairwise n-gram similarity. Undefined for SC samples (they are not particles)."""
    m = len(seqs)
    if m < 2:
        return 0.0
    total, pairs = 0.0, 0
    for i in range(m):
        for j in range(i + 1, m):
            total += jaccard_similarity(seqs[i], seqs[j], n)
            pairs += 1
    return 1.0 - (total / pairs if pairs else 0.0)


class DiversityFilter:
    """Greedy post-hoc de-duplication over weight-ranked candidates.

    A candidate is accepted only if its similarity to every already-accepted trajectory is
    below the threshold. The highest-weight candidate is always accepted, so the filter never
    returns an empty set and never re-weights anything.
    """

    def __init__(self, metric: str = "ngram", n: int = 3, threshold: float = 0.9):
        if metric not in {"ngram", "hidden_cosine"}:
            raise ValueError(f"unknown diversity metric {metric!r}")
        self.metric = metric
        self.n = n
        self.threshold = float(threshold)

    def filter(self, seqs: Sequence[Sequence[int]],
               hidden: Sequence[torch.Tensor] | None = None) -> list[int]:
        accepted: list[int] = []
        for i in range(len(seqs)):
            ok = True
            for j in accepted:
                if self.metric == "ngram":
                    sim = jaccard_similarity(seqs[i], seqs[j], self.n)
                else:
                    if hidden is None:
                        raise ValueError("hidden_cosine filter needs per-particle hidden states")
                    sim = hidden_cosine_similarity(hidden[i], hidden[j])
                if sim >= self.threshold:
                    ok = False
                    break
            if ok:
                accepted.append(i)
        return accepted