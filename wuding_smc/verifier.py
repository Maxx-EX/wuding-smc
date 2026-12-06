"""Light-weight rule-based trajectory verifier (SPEC §8.4).

Exactly two rule families, no external PRM, no learned model:

Family A — format rules, weighted additive sum.
Family B — arithmetic verification, one-vote veto (SymPy).

The score is used for **ranking only, never threshold screening**: the Phase 2a post-hoc
filter selects the highest-scoring particle, ties broken by particle weight and then particle
index. There is no absolute cutoff anywhere, so there is nothing to tune.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

try:  # SymPy is a hard dependency of Family B but not of the decoder itself
    import sympy
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    _SYMPY_AVAILABLE = True
except Exception:  # pragma: no cover - only when sympy is absent
    _SYMPY_AVAILABLE = False
    sympy = None

__all__ = ["VerifierConfig", "TrajectoryVerifier", "RuleResult", "rank_and_select"]

_TRANSFORMS = None
if _SYMPY_AVAILABLE:
    _TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


@dataclass
class RuleResult:
    name: str
    family: str
    passed: bool
    weight: float = 0.0
    severity: str = "advisory"
    detail: str = ""


@dataclass
class TrajectoryScore:
    score: float
    family_a_score: float
    hard_error: bool
    rules: list[RuleResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "family_a_score": self.family_a_score,
            "hard_error": self.hard_error,
            "rules": {r.name: r.passed for r in self.rules},
            "details": {r.name: r.detail for r in self.rules if r.detail},
        }


@dataclass
class VerifierConfig:
    weights: dict[str, float] = field(default_factory=lambda: {
        "step_numbering_continuity": 0.2,
        "delimiter_balance": 0.2,
        "answer_marker_present": 0.4,
        "clean_termination": 0.2,
    })
    marker_pattern: str = r"\\boxed\{[^{}]*\}"
    veto_floor: float = -1.0
    numeric_tolerance: float = 1e-9
    magnitude_abs_limit: float = 1e12
    hard_errors: tuple[str, ...] = ("equation_consistency", "chained_equality_propagation")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any]) -> "VerifierConfig":
        fam_a = cfg.get("family_a", {})
        weights = {k: float(v.get("weight", 0.0)) for k, v in fam_a.items()}
        if weights and not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
            raise ValueError(f"Family A weights must sum to 1.0, got {sum(weights.values())}")
        marker = fam_a.get("answer_marker_present", {}).get(
            "marker_pattern", r"\\boxed\{[^{}]*\}")
        scoring = cfg.get("scoring", {})
        fam_b = cfg.get("family_b", {})
        hard = tuple(k for k, v in fam_b.items() if v.get("severity") == "hard_error")
        return cls(
            weights=weights,
            marker_pattern=marker,
            veto_floor=float(scoring.get("veto_floor", -1.0)),
            numeric_tolerance=float(scoring.get("numeric_tolerance", 1e-9)),
            magnitude_abs_limit=float(fam_b.get("unit_magnitude_sanity", {}).get(
                "magnitude_abs_limit", 1e12)),
            hard_errors=hard,
        )


class TrajectoryVerifier:
    """Applies Family A (additive) and Family B (veto) to a finished trajectory string."""

    def __init__(self, config: VerifierConfig | None = None, require_sympy: bool = True):
        self.config = config or VerifierConfig()
        self.require_sympy = require_sympy
        if require_sympy and not _SYMPY_AVAILABLE:
            raise RuntimeError("SymPy is required for Family B arithmetic verification")

    # -- Family A ---------------------------------------------------------------------
    _STEP_RE = re.compile(r"(?:^|\n)\s*(?:[Ss]tep\s*)?(\d+)\s*[.):]")

    def rule_step_numbering(self, text: str) -> RuleResult:
        nums = [int(m.group(1)) for m in self._STEP_RE.finditer(text)]
        if len(nums) < 2:
            # A trajectory without a numbered derivation cannot violate continuity.
            return RuleResult("step_numbering_continuity", "A", True,
                              detail=f"no numbered sequence (n={len(nums)}); vacuously continuous")
        ok = all(b == a + 1 for a, b in zip(nums, nums[1:]))
        return RuleResult("step_numbering_continuity", "A", ok,
                          detail="contiguous" if ok else f"non-contiguous sequence {nums}")

    @staticmethod
    def rule_delimiter_balance(text: str) -> RuleResult:
        pairs = [("(", ")"), ("[", "]"), ("{", "}")]
        net = 0
        for left, right in pairs:
            net += abs(text.count(left) - text.count(right))
        dollars = text.count("$")
        if dollars % 2 != 0:
            net += 1
        return RuleResult("delimiter_balance", "A", net == 0,
                          detail="balanced" if net == 0 else f"imbalance {net}")

    def rule_answer_marker(self, text: str) -> RuleResult:
        matches = re.findall(self.config.marker_pattern, text)
        if not matches:
            return RuleResult("answer_marker_present", "A", False, detail="no final-answer marker")
        last = matches[-1]
        inner = last[last.find("{") + 1: last.rfind("}")]
        ok = bool(inner.strip()) and inner.count("{") == inner.count("}")
        return RuleResult("answer_marker_present", "A", ok,
                          detail="well-formed" if ok else "empty or unbalanced marker")

    @staticmethod
    def rule_clean_termination(text: str) -> RuleResult:
        stripped = text.rstrip()
        if not stripped:
            return RuleResult("clean_termination", "A", False, detail="empty trajectory")
        dangling = tuple("+-*/=,^") + ("and", "or", "thus", "so", "therefore", "because", "=:",
                                        "\\", "(", "[", "{")
        tail = stripped[-8:]
        bad = any(stripped.endswith(d) for d in dangling) or tail.rstrip().endswith(("=", "≈", "~"))
        return RuleResult("clean_termination", "A", not bad,
                          detail="dangling operator/connective at end" if bad else "clean")

    # -- Family B ---------------------------------------------------------------------
    _EQ_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d[\d\.\s\+\-\*/\(\)\^]*?(?:=\s*-?\d[\d\.\s\+\-\*/\(\)\^]*)+")

    @staticmethod
    def _numeric_value(expr: str):
        """Return a float if `expr` is a pure numeric expression, else None."""
        if not _SYMPY_AVAILABLE:
            return None
        expr = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
        expr = expr.replace("−", "-").strip()
        if not expr or not re.fullmatch(r"[0-9\.\+\-\*/\(\)\s]+", expr):
            return None
        if re.fullmatch(r"[0-9\.]*\.[0-9\.]*", expr) and expr.count(".") > 1:
            return None
        try:
            value = parse_expr(expr, transformations=_TRANSFORMS, evaluate=True)
            value = sympy.simplify(value)
            if value.free_symbols:
                return None
            if not value.is_number:
                return None
            return float(value.evalf(15))
        except Exception:
            return None

    def rule_equations(self, text: str) -> list[RuleResult]:
        """Standalone numeric equations only.

        A symbolic statement such as `x + 2 = 5` must never be read as the numeric equation
        `2 = 5`: every candidate run is required to start at a statement boundary, so a run
        that begins immediately after a variable or another digit is discarded. This is what
        keeps Family B's veto from firing on correct algebra.
        """
        results: list[RuleResult] = []
        cleaned = text.replace("\\boxed{", " ").replace("}", " ").replace("$", " ")
        for run in self._numeric_runs(cleaned):
            if "=" not in run:
                continue
            chain = [part.strip() for part in run.split("=")]
            if len(chain) < 2 or any(not part for part in chain):
                continue
            values = [self._numeric_value(p) for p in chain]
            if any(v is None for v in values):
                continue
            consistent = True
            for a, b in zip(values, values[1:]):
                tol = self.config.numeric_tolerance * max(1.0, abs(a), abs(b))
                if abs(a - b) > tol:
                    consistent = False
                    break
            results.append(RuleResult(
                "equation_consistency" if len(values) == 2 else "chained_equality_propagation",
                "B", consistent, severity="hard_error",
                detail="=".join(f"{v:g}" for v in values) + (" ok" if consistent else " MISMATCH"),
            ))
        return results

    @staticmethod
    def _numeric_runs(text: str):
        """Yield maximal numeric expression runs that begin at a statement boundary."""
        allowed = "0123456789.+-*/()^ ="
        prefix_noise = re.compile(r"(?i)\bstep\s*\d+\s*[:.)]|\b(?:q|a|answer|so|thus|therefore|hence)\s*[:.]?")
        i, n = 0, len(text)
        while i < n:
            if text[i].isdigit():
                prev = text[i - 1] if i > 0 else ""
                j = i
                while j < n and text[j] in allowed:
                    j += 1
                boundary = max(text.rfind("\n", 0, i), text.rfind(":", 0, i), text.rfind(".", 0, i))
                segment = prefix_noise.sub(" ", text[boundary + 1:i])
                if not (prev.isalnum() or prev == "_") and not re.search(r"[A-Za-z]", segment):
                    yield text[i:j]
                i = j
            else:
                i += 1

    def rule_magnitude(self, text: str) -> RuleResult:
        flagged = []
        for num in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "")):
            try:
                value = float(num)
            except ValueError:
                continue
            if abs(value) > self.config.magnitude_abs_limit:
                flagged.append(num)
        return RuleResult("unit_magnitude_sanity", "B", not flagged, severity="advisory",
                          detail="gross magnitude: " + ",".join(flagged) if flagged else "")

    # -- aggregation ------------------------------------------------------------------
    def score(self, text: str) -> TrajectoryScore:
        rules = [
            self.rule_step_numbering(text),
            self.rule_delimiter_balance(text),
            self.rule_answer_marker(text),
            self.rule_clean_termination(text),
        ]
        for r in rules:
            r.weight = self.config.weights.get(r.name, 0.0)
            r.family = "A"

        family_a = sum(r.weight for r in rules if r.passed)

        hard_rules = self.rule_equations(text)
        hard_error = any((not r.passed) and r.severity == "hard_error" for r in hard_rules)
        advisory = self.rule_magnitude(text)
        all_rules = rules + hard_rules + [advisory]

        value = self.config.veto_floor if hard_error else family_a
        return TrajectoryScore(score=float(value), family_a_score=float(family_a),
                              hard_error=hard_error, rules=all_rules)


def rank_and_select(scores: Sequence[float], log_weights: torch.Tensor) -> int:
    """§8.4 selection rule: highest score; ties broken by weight, then by particle index."""
    if len(scores) != log_weights.numel():
        raise ValueError("score / weight length mismatch")
    best = None
    for i, score in enumerate(scores):
        key = (float(score), float(log_weights[i].item()), -i)
        if best is None or key > best[0]:
            best = (key, i)
    return int(best[1])