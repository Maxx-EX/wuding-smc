"""Backend protocol shared by every model adapter.

A backend owns the KV cache of a *batch of particles* and must be able to duplicate
particles after resampling. Copy semantics are full duplication by default (§6.2);
lazy copy is an opt-in optimisation that lives behind the same interface.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol, runtime_checkable

import torch


class LogitsOut(NamedTuple):
    logits: torch.Tensor          # [B, V] — dtype as produced by the model (fp16 permitted)
    hidden: torch.Tensor | None   # [B, D] — last-layer hidden state, used by diversity metrics


@runtime_checkable
class Backend(Protocol):
    vocab_size: int
    eos_token_id: int | None
    pad_token_id: int | None
    hidden_size: int
    n_layers: int
    n_kv_heads: int
    head_dim: int

    def prefill(self, input_ids: torch.Tensor) -> LogitsOut:
        """Consume a prompt of shape [B, T] and return next-token logits per row."""

    def step(self, tokens: torch.Tensor) -> LogitsOut:
        """Consume one token per row, shape [B], and return next-token logits."""

    def reorder(self, order: torch.Tensor) -> None:
        """Reorder (and duplicate) the KV cache of the batch: new slot i <- old slot order[i]."""

    def truncate(self, length: int) -> None:
        """Drop cached positions beyond `length` (used by the output-lock policy)."""

    def clone(self) -> "Backend":
        """Independent copy of the cache (full duplication)."""

    def cache_len(self) -> int:
        """Number of cached positions."""

    def num_parameters(self) -> int:
        """Parameter count, used by the §6.2 lazy-copy trigger check."""