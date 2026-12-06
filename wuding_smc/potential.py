"""Potential functions psi_t for twisted SMC (SPEC §2.2, §2.3, §8.3).

Contract
--------
`log_psi(seqs, step, hidden)` returns log psi_t(x_{1:t}) for every particle, FP32, shape [N].
The decoder keeps the previous step's value per particle and forms

    Delta psi_t^(i) = psi_t(x_{1:t}^(i)) / psi_{t-1}(x_{1:t-1}^(i))

which, by §2.2, is the *only* correct way to add a potential to the incremental weight:
the previous-step potential must sit in the denominator or the target silently becomes
p * psi_T * psi_{T-1} * ... * psi_1.

`on_resample(order)` must be called with the same index vector used for the KV cache and the
log-weights, otherwise a particle inherits another particle's history while keeping its own
potential memory.

Phase gating: constructing anything other than IdentityPotential outside phase 2b raises,
which is what keeps Phase 2a results from being reported as PRMC (§1, §8.2).
"""

from __future__ import annotations

import math
import re
from typing import Callable, Protocol

import torch

__all__ = [
    "Potential",
    "IdentityPotential",
    "RuleRelaxationPotential",
    "HiddenConsistencyPotential",
    "build_potential",
    "delta_log_psi",
    "delta_psi",
]

_STEP_RE = re.compile(r"(?:^|\n)\s*(?:[Ss]tep\s*)?(\d+)\s*[.):]")


class Potential(Protocol):
    kind: str

    def reset(self, n_particles: int) -> None: ...
    def log_psi(self, seqs: torch.Tensor, step: int,
                hidden: torch.Tensor | None = None) -> torch.Tensor: ...
    def on_resample(self, order: torch.Tensor) -> None: ...


class IdentityPotential:
    """psi_t == 1 — NQPD and Phase 2a. Nothing to store, nothing to reorder."""

    kind = "identity"

    def reset(self, n_particles: int) -> None:
        return None

    def log_psi(self, seqs: torch.Tensor, step: int, hidden: torch.Tensor | None = None) -> torch.Tensor:
        return torch.zeros(seqs.size(0), dtype=torch.float32)

    def on_resample(self, order: torch.Tensor) -> None:
        return None


class RuleRelaxationPotential:
    """§8.3 option 1 — continuous relaxation of the light-weight rule score.

    psi_t = exp(beta * r_t(prefix)), with r_t in [0, 1] the soft, prefix-only version of the
    Family A format score. Rule scores are not probabilities: enabling this potential is
    therefore only admissible after the distortion probe has quantified the induced shift
    (§8.3), which the harness enforces separately via `assert_distortion_gate`.
    """

    kind = "rule_relaxation"

    def __init__(
        self,
        decode_fn: Callable[[list[int]], str],
        beta: float = 1.0,
        weights: dict[str, float] | None = None,
    ):
        self.decode_fn = decode_fn
        self.beta = float(beta)
        self.weights = weights or {
            "step_numbering_continuity": 0.2,
            "delimiter_balance": 0.2,
            "answer_marker_present": 0.4,
        }
        self._norm = sum(self.weights.values())

    # -- soft rule scores -------------------------------------------------------------
    def _numbering(self, text: str) -> float:
        nums = [int(m.group(1)) for m in _STEP_RE.finditer(text)]
        if len(nums) < 2:
            return 0.2
        good = sum(1 for a, b in zip(nums, nums[1:]) if b == a + 1)
        return good / (len(nums) - 1)

    def _delimiters(self, text: str) -> float:
        net = abs(text.count("(") - text.count(")"))
        net += abs(text.count("{") - text.count("}"))
        net += abs(text.count("[") - text.count("]"))
        return math.exp(-float(net))

    def _marker(self, text: str) -> float:
        return 1.0 if re.search(r"\\boxed\{[^{}]*\}", text) else 0.0

    def score(self, text: str) -> float:
        parts = {
            "step_numbering_continuity": self._numbering(text),
            "delimiter_balance": self._delimiters(text),
            "answer_marker_present": self._marker(text),
        }
        return sum(self.weights[k] * parts[k] for k in self.weights) / self._norm

    # -- potential --------------------------------------------------------------------
    def reset(self, n_particles: int) -> None:
        return None

    def log_psi(self, seqs: torch.Tensor, step: int, hidden: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.empty(seqs.size(0), dtype=torch.float32)
        for i in range(seqs.size(0)):
            text = self.decode_fn(seqs[i].tolist())
            out[i] = self.beta * self.score(text)
        return out

    def on_resample(self, order: torch.Tensor) -> None:
        return None


class HiddenConsistencyPotential:
    """§8.3 option 2 — self-consistency proxy from hidden-state agreement.

    psi_t = exp(beta * cos(h_t, EMA_{t})) with the cosine rescaled to [0, 1]. It measures
    whether the trajectory keeps pointing in the same representational direction as it
    develops, i.e. "agreement between early and later steps". Same gating as option 1.
    """

    kind = "hidden_consistency"

    def __init__(self, beta: float = 1.0, decay: float = 0.7):
        self.beta = float(beta)
        self.decay = float(decay)
        self._ema: torch.Tensor | None = None

    def reset(self, n_particles: int) -> None:
        self._ema = None

    def log_psi(self, seqs: torch.Tensor, step: int, hidden: torch.Tensor | None = None) -> torch.Tensor:
        if hidden is None:
            return torch.zeros(seqs.size(0), dtype=torch.float32)
        h = hidden.float().detach()
        if self._ema is None:
            self._ema = h.clone()
            return torch.zeros(h.size(0), dtype=torch.float32)
        cos = torch.nn.functional.cosine_similarity(h, self._ema, dim=-1)
        score = (cos + 1.0) / 2.0
        self._ema = self.decay * self._ema + (1.0 - self.decay) * h
        return self.beta * score

    def on_resample(self, order: torch.Tensor) -> None:
        if self._ema is not None:
            self._ema = self._ema.index_select(0, order.to(torch.long))


def build_potential(spec, decode_fn: Callable[[list[int]], str] | None = None) -> Potential:
    """Construct the potential declared by DecodeSpec, enforcing the phase gate."""
    kind = spec.potential.kind
    if kind == "identity":
        return IdentityPotential()
    if spec.phase != "2b":
        raise ValueError(f"potential kind {kind!r} requires phase 2b (current phase {spec.phase!r})")
    if not spec.potential.signal_source_declared:
        raise ValueError("signal_source_declared must be true before using psi != 1 (§8.3)")
    if kind == "rule_relaxation":
        if decode_fn is None:
            raise ValueError("rule_relaxation potential needs a tokenizer decode_fn")
        return RuleRelaxationPotential(decode_fn=decode_fn, beta=spec.potential.beta)
    if kind == "hidden_consistency":
        return HiddenConsistencyPotential(beta=spec.potential.beta)
    raise ValueError(f"unknown potential kind {kind!r}")


# --------------------------------------------------------------------------------------
# Delta-psi helpers (§2.3) — per particle, never a global scalar
# --------------------------------------------------------------------------------------
def delta_log_psi(log_psi_t: torch.Tensor, log_psi_prev: torch.Tensor,
                  clip: float | None = None) -> torch.Tensor:
    delta = log_psi_t.float() - log_psi_prev.float()
    if clip is not None and clip > 0:
        delta = torch.clamp(delta, min=-float(clip), max=float(clip))
    return delta


def delta_psi(log_psi_t: torch.Tensor, log_psi_prev: torch.Tensor) -> torch.Tensor:
    """exp of the log delta — the reportable per-particle Delta psi_t^(i)."""
    return (log_psi_t.float() - log_psi_prev.float()).exp()