"""Exact small-alphabet language model with a *known* distribution.

Purpose: the statistical correctness tests (unbiasedness of NQPD, no cumulative drift of
the twisted potential) need an oracle. A first-order Markov chain over an alphabet of a few
tokens has an exactly enumerable distribution over full sequences, so the Monte Carlo
particle approximation can be compared against ground truth instead of against itself.

`temperature` and truncation are supported through the same code path as any backend: the
returned logits are log p, so `softmax(logits) == p` exactly at temperature 1 with no
truncation, which is the configuration every statistical test uses.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .base import LogitsOut

__all__ = ["TableBackend"]


class TableBackend:
    def __init__(
        self,
        transition: Sequence[Sequence[float]] | np.ndarray,
        initial: Sequence[float] | None = None,
        eos_token_id: int | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        p = np.asarray(transition, dtype=np.float64)
        if p.ndim != 2 or p.shape[0] != p.shape[1]:
            raise ValueError("transition must be a square [V, V] matrix")
        if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-9):
            raise ValueError("each transition row must be a probability vector")
        self.transition = p
        self.initial = (
            np.full(p.shape[0], 1.0 / p.shape[0]) if initial is None
            else np.asarray(initial, dtype=np.float64)
        )
        if not np.isclose(self.initial.sum(), 1.0, atol=1e-9):
            raise ValueError("initial distribution must sum to 1")
        self.vocab_size = p.shape[0]
        self.hidden_size = self.vocab_size      # one-hot stand-in for a hidden state
        self.n_layers = 0
        self.n_kv_heads = 1
        self.head_dim = 1
        self.eos_token_id = eos_token_id
        self.pad_token_id = eos_token_id if eos_token_id is not None else 0
        self.dtype = dtype
        self._len = 0

    # -- forward ----------------------------------------------------------------------
    def prefill(self, input_ids: torch.Tensor) -> LogitsOut:
        if input_ids.dim() != 2:
            raise ValueError("prefill expects [B, T]")
        last = input_ids[:, -1].to(torch.long).cpu().numpy()
        self._len = input_ids.size(1)
        logits = np.log(self.transition[last] + 1e-300)
        return LogitsOut(self._to_tensor(logits), self._one_hot(last))

    def step(self, tokens: torch.Tensor) -> LogitsOut:
        if tokens.dim() != 1:
            raise ValueError("step expects [B]")
        ids = tokens.to(torch.long).cpu().numpy()
        self._len += 1
        logits = np.log(self.transition[ids] + 1e-300)
        return LogitsOut(self._to_tensor(logits), self._one_hot(ids))

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=self.dtype)

    def _one_hot(self, ids: np.ndarray) -> torch.Tensor:
        out = torch.zeros(len(ids), self.vocab_size)
        out[torch.arange(len(ids)), torch.as_tensor(ids)] = 1.0
        return out

    # -- the table has no real cache; the interface still has to behave ------------------
    def reorder(self, order: torch.Tensor) -> None:
        return None

    def truncate(self, length: int) -> None:
        self._len = min(self._len, length)

    def clone(self) -> "TableBackend":
        new = TableBackend(self.transition, self.initial, self.eos_token_id, self.dtype)
        new._len = self._len
        return new

    def cache_len(self) -> int:
        return self._len

    def num_parameters(self) -> int:
        return int(self.transition.size)

    # -- oracle -----------------------------------------------------------------------
    def sequence_probabilities(self, seq_len: int, start_token: int | None = None
                               ) -> dict[tuple[int, ...], float]:
        """Exact p(x_1..x_T) for every sequence of length T (vocabulary must stay tiny).

        `start_token` pins the conditioning prompt token: with a prompt, the first generated
        token is drawn from transition[start_token], not from the stationary `initial`
        distribution. Getting this wrong is exactly the off-by-one that makes an oracle
        disagree with a correct sampler.
        """
        dist: dict[tuple[int, ...], float] = {(): 1.0}
        for t in range(seq_len):
            nxt: dict[tuple[int, ...], float] = {}
            for prefix, prob in dist.items():
                for tok in range(self.vocab_size):
                    if t == 0:
                        step_prob = (self.initial[tok] if start_token is None
                                     else self.transition[start_token, tok])
                    else:
                        step_prob = self.transition[prefix[-1], tok]
                    if step_prob > 0:
                        nxt[prefix + (tok,)] = prob * step_prob
            dist = nxt
        return dist

    def token_logprob(self, prefix: Sequence[int], token: int) -> float:
        """log p(token | prefix) exactly — the oracle for per-step potential comparisons."""
        if not prefix:
            return float(np.log(self.initial[token] + 1e-300))
        return float(np.log(self.transition[prefix[-1], token] + 1e-300))