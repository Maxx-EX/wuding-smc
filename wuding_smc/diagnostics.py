"""Diagnostics required by the benchmark protocol (SPEC §5.1, §5.6, §12.5).

Three of these are not optional: the ESS decay curve, the resampling trigger frequency and the
inter-particle diversity trend. Gate 1 is decided directly from them, so they are recorded by
the decoder itself rather than reconstructed afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from .utils import mean_std, percentile_summary

__all__ = [
    "StepRecord",
    "Diagnostics",
    "gate1_machine_dynamics",
    "streaming_divergence",
]


@dataclass
class StepRecord:
    t: int
    ess: float
    resampled: bool
    n_active: int
    best_index: int
    n_distinct_prefixes: int
    max_weight: float
    delta_psi_max: float = 1.0
    latency_ms: float = 0.0


@dataclass
class Diagnostics:
    n_particles: int
    tau: float
    steps: list[StepRecord] = field(default_factory=list)
    stream_tokens: list[int] = field(default_factory=list)
    selected_tokens: list[int] = field(default_factory=list)
    generated_forward_tokens: int = 0
    prompt_forward_tokens: int = 0
    lock_deviation: int = 0
    kv_bytes_peak: int = 0

    # -- curves -----------------------------------------------------------------------
    def ess_curve(self) -> list[float]:
        return [s.ess for s in self.steps]

    def trigger_rate(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s.resampled) / len(self.steps)

    def trigger_count(self) -> int:
        return sum(1 for s in self.steps if s.resampled)

    def diversity_trend(self) -> list[int]:
        return [s.n_distinct_prefixes for s in self.steps]

    def diversity_ratio(self) -> float:
        if not self.steps:
            return 0.0
        return sum(s.n_distinct_prefixes for s in self.steps) / (len(self.steps) * self.n_particles)

    def latency_stats(self) -> dict[str, float]:
        if not self.steps:
            return {}
        lat = [s.latency_ms for s in self.steps]
        mean, std = mean_std(lat)
        out = {"mean_ms": mean, "std_ms": std, "per_token_ms": mean}
        out.update(percentile_summary(lat, (50, 95)))
        return out

    def tokens_per_second(self) -> float:
        if not self.steps:
            return 0.0
        total = sum(s.latency_ms for s in self.steps) / 1000.0
        return len(self.steps) / total if total > 0 else 0.0

    def streaming_divergence_rate(self) -> float:
        return streaming_divergence(self.stream_tokens, self.selected_tokens)

    def summary(self) -> dict[str, Any]:
        ess = self.ess_curve()
        return {
            "n_particles": self.n_particles,
            "decoding_steps": len(self.steps),
            "resampling_triggers": self.trigger_count(),
            "trigger_rate": self.trigger_rate(),
            "ess_min": min(ess) if ess else None,
            "ess_final": ess[-1] if ess else None,
            "diversity_ratio": self.diversity_ratio(),
            "generated_forward_tokens": self.generated_forward_tokens,
            "prompt_forward_tokens": self.prompt_forward_tokens,
            "streaming_divergence_rate": self.streaming_divergence_rate(),
            "lock_deviation": self.lock_deviation,
            "latency": self.latency_stats(),
            "tokens_per_second": self.tokens_per_second(),
            "kv_bytes_peak": self.kv_bytes_peak,
        }


def streaming_divergence(stream: Sequence[int], final: Sequence[int]) -> float:
    """Fraction of positions where the streamed prefix disagrees with the final sequence (§4.1).

    Streaming is a real-time snapshot of the maximum-weight particle and is explicitly
    non-committal: a later resample may discard or duplicate that trajectory.
    """
    if not stream:
        return 0.0
    n = min(len(stream), len(final))
    if n == 0:
        return 1.0
    mismatches = sum(1 for i in range(n) if stream[i] != final[i])
    mismatches += abs(len(stream) - len(final))
    return mismatches / max(len(stream), len(final))


def gate1_machine_dynamics(diag: Diagnostics) -> dict[str, Any]:
    """Gate 1 machine-dynamics criteria (§12.5).

    1. resampling trigger rate in [5%, 50%];
    2. ESS crosses below N/2 at least once and later recovers above N/2.
    Both must hold; a failure means the resampling/weighting implementation is wrong,
    not that the hypothesis is wrong.
    """
    n = diag.n_particles
    half = n / 2.0
    ess = diag.ess_curve()
    rate = diag.trigger_rate()

    dipped = False
    recovered = False
    min_ess = float("inf")
    for value in ess:
        min_ess = min(min_ess, value)
        if value < half:
            dipped = True
        elif dipped and value > half:
            recovered = True

    failures = []
    if not (0.05 <= rate <= 0.50):
        failures.append(
            f"trigger rate {rate:.3f} outside [0.05, 0.50]"
            + (" — weights never differentiated" if rate < 0.05 else " — thrashing / diversity collapse")
        )
    if not dipped:
        failures.append(f"ESS never fell below N/2 ({half:.1f}); min ESS = {min_ess:.2f}")
    if not recovered:
        failures.append("ESS never recovered above N/2 after dipping")

    return {
        "n_particles": n,
        "trigger_rate": rate,
        "triggers": diag.trigger_count(),
        "steps": len(ess),
        "ess_min": None if min_ess == float("inf") else min_ess,
        "dipped_below_half": dipped,
        "recovered_above_half": recovered,
        "passed": not failures,
        "failures": failures,
    }