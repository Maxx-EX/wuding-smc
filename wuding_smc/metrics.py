"""Metrics, answer extraction and the fairness bookkeeping of SPEC §5.

The two conventions that make or break comparability live here:

* pass@k is over **independent full runs**, estimated with the unbiased Chen et al. estimator;
* SMC-vote pass@1 is the only number comparable to Self-Consistency's vote accuracy, because
  the SC trial internally aggregates N samples.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .utils import mean_std, wilson_interval

__all__ = [
    "extract_answer",
    "normalize_answer",
    "answers_match",
    "majority_vote",
    "pass_at_k",
    "accuracy",
    "combined_ci_contains",
    "compute_match",
    "aggregate_seeds",
    "bootstrap_ci",
    "sanity_check_vote_agreement",
]

_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_ANSWER_IS = re.compile(r"(?:final\s+)?answer\s*(?:is|:)\s*([^\n\.\.]+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def extract_answer(text: str) -> str | None:
    """Final-answer extraction: \\boxed{} first, then 'answer is X', then the last number."""
    m = _BOXED.findall(text or "")
    if m:
        return m[-1].strip().rstrip(".").strip()
    m2 = _ANSWER_IS.findall(text or "")
    if m2:
        return m2[-1].strip().rstrip(".").strip()
    nums = _NUMBER.findall(text or "")
    if nums:
        return nums[-1]
    return None


def normalize_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = ans.strip().replace(",", "").replace("$", "").replace("\\%", "%")
    s = s.replace(" ", "")
    s = s.rstrip(".")
    # fraction -> float when both sides are integers
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m and int(m.group(2)) != 0:
        return f"{(int(m.group(1)) / int(m.group(2))):.6g}"
    try:
        value = float(s)
        if value.is_integer():
            return str(int(value))
        return f"{value:.6g}"
    except ValueError:
        return s.lower()


def answers_match(pred: str | None, gold: str | None, tol: float = 1e-4) -> bool:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p is None or g is None:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) <= tol
    except ValueError:
        return False


def majority_vote(answers: Sequence[str | None]) -> str | None:
    """Majority vote with a deterministic tie-break: highest count, then first occurrence."""
    counts: dict[str, int] = {}
    order: dict[str, int] = {}
    for i, a in enumerate(answers):
        key = normalize_answer(a)
        if key is None:
            continue
        counts[key] = counts.get(key, 0) + 1
        order.setdefault(key, i)
    if not counts:
        return None
    best = max(counts.items(), key=lambda kv: (kv[1], -order[kv[0]]))[0]
    return best


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021). n = runs, c = successful runs."""
    if k <= 0:
        raise ValueError("k must be >= 1")
    if c < 0 or n < 0 or c > n:
        raise ValueError("require 0 <= c <= n")
    if n - c < k:
        return 1.0
    # 1 - C(n-c, k) / C(n, k), accumulated in log space for numerical safety
    log_num = sum(math.log(n - c - i) - math.log(n - i) for i in range(k))
    return 1.0 - math.exp(log_num)


def accuracy(preds: Sequence[str | None], golds: Sequence[str | None]) -> tuple[float, int, int]:
    if len(preds) != len(golds):
        raise ValueError("prediction / gold length mismatch")
    correct = sum(1 for p, g in zip(preds, golds) if answers_match(p, g))
    return (correct / len(golds) if golds else 0.0, correct, len(golds))


def combined_ci_contains(acc_a: float, n_a: int, acc_b: float, n_b: int) -> bool:
    """SPEC §5.6 sanity check: NQPD vote vs SC vote must lie inside the combined 95% CI.

    NQPD particles correlate after resampling, so its vote carries strictly larger variance
    than independent SC samples even in a perfectly correct implementation. The tolerance is
    therefore the *combined* CI half-width, not "within noise" of a single interval.
    """
    lo_a, hi_a = wilson_interval(int(round(acc_a * n_a)), n_a)
    lo_b, hi_b = wilson_interval(int(round(acc_b * n_b)), n_b)
    half_a, half_b = (hi_a - lo_a) / 2.0, (hi_b - lo_b) / 2.0
    combined = math.hypot(half_a, half_b)
    return abs(acc_a - acc_b) <= combined


def compute_match(mean_a: float, mean_b: float, tol: float = 0.10) -> dict[str, Any]:
    """SPEC §5.3: judge on configuration means only, ±10% of the larger mean."""
    if mean_a <= 0 and mean_b <= 0:
        return {"matched": True, "relative_gap": 0.0, "tol": tol}
    denom = max(mean_a, mean_b)
    gap = abs(mean_a - mean_b) / denom if denom > 0 else 0.0
    return {"matched": gap <= tol, "relative_gap": gap, "tol": tol,
            "mean_a": mean_a, "mean_b": mean_b}


@dataclass
class SeedAggregate:
    metric: str
    per_seed: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return mean_std(self.per_seed)[0]

    @property
    def std(self) -> float:
        return mean_std(self.per_seed)[1]

    def format(self) -> str:
        return f"{self.mean * 100:.2f} ± {self.std * 100:.2f}"


def aggregate_seeds(per_seed: Iterable[float], metric: str = "accuracy") -> SeedAggregate:
    return SeedAggregate(metric=metric, per_seed=[float(x) for x in per_seed])


def sanity_check_vote_agreement(nqpd_vote: float, nqpd_n: int, sc_vote: float, sc_n: int) -> dict[str, Any]:
    """Wraps the §5.6 CI rule and names the three usual culprits when it fails."""
    ok = combined_ci_contains(nqpd_vote, nqpd_n, sc_vote, sc_n)
    return {
        "within_combined_ci": ok,
        "delta": abs(nqpd_vote - sc_vote),
        "verdict": "expected (particle correlation)" if ok else "INVESTIGATE implementation",
        "suspects": [] if ok else [
            "weight accumulation (missing log-space update or FP32 violation)",
            "resampling weight reset (§2.5)",
            "KV cache aliasing after duplication",
        ],
    }

def bootstrap_ci(correct: Sequence[bool], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> dict[str, Any]:
    """Percentile bootstrap over *items* for a single method.

    Seed-to-seed spread (the ± in the tables) answers "does this reproduce?"; the bootstrap
    answers "how much of this number is item sampling?". At 24 items the second question matters
    far more — a 4-point gap between two methods is inside the noise floor either way.
    """
    import random

    data = [bool(c) for c in correct]
    n = len(data)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    mean = sum(data) / n
    rng = random.Random(seed)
    boots = sorted(sum(data[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int((alpha / 2) * (n_boot - 1))]
    hi = boots[int((1 - alpha / 2) * (n_boot - 1))]
    return {"mean": mean, "lo": lo, "hi": hi, "n": n, "n_boot": n_boot, "alpha": alpha}
