"""Particle state and the step-level snapshot system (SPEC §9.3).

Records, per decoding step: particle sequence, hidden state, log-weight and survival marker.
Snapshots can be inspected forward and backward and reset for debugging — which is what makes
"why did this trajectory die" answerable without re-running the sampler.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch

__all__ = ["ParticleSnapshot", "ParticlePool"]


@dataclass
class ParticleSnapshot:
    step: int
    tokens: torch.Tensor            # [N, t] int64 — committed tokens only
    log_weights: torch.Tensor       # [N] fp32
    finished: torch.Tensor          # [N] bool
    log_psi_prev: torch.Tensor      # [N] fp32 — per-particle potential memory (§2.3)
    survival: torch.Tensor          # [N] int64 — descendants produced by the last resample
    hidden: torch.Tensor | None = None   # [N, D] last-layer hidden state, optional

    def clone(self) -> "ParticleSnapshot":
        return copy.deepcopy(self)


class ParticlePool:
    """Growable token buffer + snapshot history for N particles."""

    def __init__(self, n_particles: int, max_len: int, pad_id: int = 0):
        self.n = n_particles
        self.max_len = max_len
        self.pad_id = pad_id
        self.tokens = torch.full((n_particles, max_len), pad_id, dtype=torch.long)
        self.lengths = torch.zeros(n_particles, dtype=torch.long)
        self.log_weights = torch.full((n_particles,), -float(torch.log(torch.tensor(float(n_particles)))))
        self.finished = torch.zeros(n_particles, dtype=torch.bool)
        self.log_psi_prev = torch.zeros(n_particles, dtype=torch.float32)
        self.survival = torch.ones(n_particles, dtype=torch.long)
        self.hidden: torch.Tensor | None = None
        self.snapshots: list[ParticleSnapshot] = []
        self._cursor = -1

    # -- writing ----------------------------------------------------------------------
    def append(self, step: int, tokens: torch.Tensor) -> None:
        if step >= self.max_len:
            raise IndexError(f"step {step} exceeds max_len {self.max_len}")
        self.tokens[:, step] = tokens.to(torch.long)
        self.lengths = torch.minimum(self.lengths + 1, torch.full_like(self.lengths, step + 1))

    def set_state(self, log_weights: torch.Tensor, finished: torch.Tensor | None = None,
                  log_psi_prev: torch.Tensor | None = None,
                  hidden: torch.Tensor | None = None) -> None:
        self.log_weights = log_weights.float().clone()
        if finished is not None:
            self.finished = finished.bool().clone()
        if log_psi_prev is not None:
            self.log_psi_prev = log_psi_prev.float().clone()
        if hidden is not None:
            self.hidden = hidden.clone()

    def reorder(self, order: torch.Tensor) -> None:
        """Apply a resampling index vector to every per-particle quantity, in one place."""
        idx = order.to(torch.long)
        self.tokens = self.tokens.index_select(0, idx)
        self.lengths = self.lengths.index_select(0, idx)
        self.finished = self.finished.index_select(0, idx)
        self.log_psi_prev = self.log_psi_prev.index_select(0, idx)
        if self.hidden is not None:
            self.hidden = self.hidden.index_select(0, idx)
        counts = torch.zeros(self.n, dtype=torch.long)
        counts.index_add_(0, idx, torch.ones_like(idx))
        self.survival = counts

    # -- snapshots --------------------------------------------------------------------
    def snapshot(self, step: int) -> ParticleSnapshot:
        t = step + 1
        snap = ParticleSnapshot(
            step=step,
            tokens=self.tokens[:, :t].clone(),
            log_weights=self.log_weights.clone(),
            finished=self.finished.clone(),
            log_psi_prev=self.log_psi_prev.clone(),
            survival=self.survival.clone(),
            hidden=None if self.hidden is None else self.hidden.clone(),
        )
        self.snapshots.append(snap)
        self._cursor = len(self.snapshots) - 1
        return snap

    def forward(self) -> ParticleSnapshot:
        if not self.snapshots:
            raise IndexError("no snapshots recorded")
        self._cursor = min(self._cursor + 1, len(self.snapshots) - 1)
        return self.snapshots[self._cursor]

    def backward(self) -> ParticleSnapshot:
        if not self.snapshots:
            raise IndexError("no snapshots recorded")
        self._cursor = max(self._cursor - 1, 0)
        return self.snapshots[self._cursor]

    def reset_to(self, index: int) -> ParticleSnapshot:
        if not -len(self.snapshots) <= index < len(self.snapshots):
            raise IndexError(f"snapshot index {index} out of range")
        self._cursor = index % len(self.snapshots)
        snap = self.snapshots[self._cursor]
        width = snap.tokens.size(1)
        self.tokens = torch.full_like(self.tokens, self.pad_id)
        self.tokens[:, :width] = snap.tokens
        self.lengths = torch.full((self.n,), width, dtype=torch.long)
        self.log_weights = snap.log_weights.clone()
        self.finished = snap.finished.clone()
        self.log_psi_prev = snap.log_psi_prev.clone()
        self.survival = snap.survival.clone()
        self.hidden = None if snap.hidden is None else snap.hidden.clone()
        return snap

    # -- reading ----------------------------------------------------------------------
    def sequences(self, max_len: int | None = None) -> torch.Tensor:
        width = self.max_len if max_len is None else max_len
        return self.tokens[:, :width]

    def __len__(self) -> int:
        return self.n