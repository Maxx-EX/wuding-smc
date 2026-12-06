"""Generation router (SPEC §9.4).

Four configurable output-selection rules. `max_weight` is the default because it is the only
one that is a pure snapshot of the particle approximation; the others are product-surface
choices and are labeled as such wherever they are reported.

`weighted_fusion` builds a token-level weighted vote over aligned particles. Particles that
diverge from the fused prefix drop out of the vote at the divergence point, so the fused
sequence is always a real prefix-supported path, never an arithmetic average of tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from .utils import normalized_weights

__all__ = ["RouterResult", "GenerationRouter"]


@dataclass
class RouterResult:
    index: int
    tokens: list[int]
    candidates: list[dict[str, Any]] = field(default_factory=list)


class GenerationRouter:
    def __init__(self, mode: str = "max_weight", top_k: int = 8):
        if mode not in {"max_weight", "prob_weighted_sample", "top_k", "weighted_fusion"}:
            raise ValueError(f"unknown router mode {mode!r}")
        self.mode = mode
        self.top_k = max(1, int(top_k))

    # -- public -----------------------------------------------------------------------
    def select(self, particle_tokens: torch.Tensor, log_weights: torch.Tensor,
               lengths: torch.Tensor | None = None,
               generator: torch.Generator | None = None) -> RouterResult:
        n = particle_tokens.size(0)
        if lengths is None:
            lengths = torch.full((n,), particle_tokens.size(1), dtype=torch.long)
        seqs = [particle_tokens[i, : int(lengths[i])].tolist() for i in range(n)]
        w = normalized_weights(log_weights)
        candidates = self._rank(seqs, w)

        if self.mode == "max_weight":
            index = int(torch.argmax(log_weights).item())
            return RouterResult(index=index, tokens=seqs[index], candidates=candidates)

        if self.mode == "prob_weighted_sample":
            idx = int(torch.multinomial(w, num_samples=1, generator=generator).item())
            return RouterResult(index=idx, tokens=seqs[idx], candidates=candidates)

        if self.mode == "top_k":
            k = min(self.top_k, n)
            index = candidates[0]["index"]
            return RouterResult(index=index, tokens=seqs[index], candidates=candidates[:k])

        if self.mode == "weighted_fusion":
            fused = self._fuse(seqs, w)
            return RouterResult(index=-1, tokens=fused, candidates=candidates)

        raise AssertionError("unreachable")

    # -- internals --------------------------------------------------------------------
    @staticmethod
    def _rank(seqs: list[list[int]], w: torch.Tensor) -> list[dict[str, Any]]:
        order = torch.argsort(w, descending=True).tolist()
        return [
            {"index": int(i), "weight": float(w[i].item()), "length": len(seqs[int(i)]),
             "tokens": seqs[int(i)]}
            for i in order
        ]

    @staticmethod
    def _fuse(seqs: list[list[int]], w: torch.Tensor) -> list[int]:
        max_len = max(len(s) for s in seqs)
        fused: list[int] = []
        alive = list(range(len(seqs)))
        for pos in range(max_len):
            votes: dict[int, float] = {}
            for i in alive:
                if pos < len(seqs[i]) and seqs[i][:pos] == fused:
                    votes[seqs[i][pos]] = votes.get(seqs[i][pos], 0.0) + float(w[i].item())
            if not votes:
                break
            token = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            fused.append(token)
        return fused