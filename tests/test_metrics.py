"""Metrics, aggregation symmetry and the §5.3 / §5.6 fairness bookkeeping."""

from __future__ import annotations

import math

import pytest

from wuding_smc.metrics import (
    accuracy,
    aggregate_seeds,
    answers_match,
    combined_ci_contains,
    compute_match,
    extract_answer,
    majority_vote,
    normalize_answer,
    pass_at_k,
    sanity_check_vote_agreement,
)


def test_extract_answer_prefers_boxed_then_answer_is_then_last_number():
    assert extract_answer("so 3+4=7 \\boxed{7}") == "7"
    assert extract_answer("Step 1: 5\nThe answer is 5.") == "5"
    assert extract_answer("therefore 42") == "42"
    assert extract_answer("no digits here") is None


def test_normalization_handles_commas_fractions_and_floats():
    assert normalize_answer("1,234") == "1234"
    assert normalize_answer("3/4") == "0.75"
    assert normalize_answer("7.0") == "7"
    assert normalize_answer("$12.") == "12"


def test_answers_match_uses_numeric_tolerance():
    assert answers_match("7", "7.0")
    assert answers_match("0.3333333", "1/3")
    assert not answers_match("7", "8")
    assert not answers_match(None, "7")


def test_majority_vote_breaks_ties_by_first_occurrence():
    assert majority_vote(["7", "8", "7"]) == "7"
    assert majority_vote(["7", "8"]) == "7"      # tie -> first seen
    assert majority_vote([None, None]) is None
    assert majority_vote(["1/2", "0.5", "3"]) == "0.5"


def test_pass_at_k_estimator_endpoints():
    assert pass_at_k(10, 10, 1) == pytest.approx(1.0)
    assert pass_at_k(10, 0, 1) == pytest.approx(0.0)
    assert pass_at_k(10, 5, 1) == pytest.approx(0.5)
    # a single success among n runs gives pass@k = k/n for k <= n
    assert pass_at_k(10, 1, 10) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pass_at_k(5, 6, 1)


def test_pass_at_k_is_monotone_in_k():
    values = [pass_at_k(20, 3, k) for k in (1, 5, 10, 20)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_accuracy_counts_correct_predictions():
    acc, correct, total = accuracy(["7", "8", None], ["7", "7", "1"])
    assert (correct, total) == (1, 3)
    assert acc == pytest.approx(1 / 3)


def test_combined_ci_tolerates_particle_correlation():
    # 2.5 points apart on 200 items: inside the combined interval (the §5.6 expectation)
    assert combined_ci_contains(0.60, 200, 0.575, 200) is True
    # 25 points apart: a real implementation gap, not noise
    assert combined_ci_contains(0.60, 200, 0.35, 200) is False


def test_sanity_check_names_the_three_usual_suspects():
    ok = sanity_check_vote_agreement(0.60, 200, 0.58, 200)
    assert ok["within_combined_ci"] is True and ok["suspects"] == []
    bad = sanity_check_vote_agreement(0.60, 200, 0.20, 200)
    assert bad["within_combined_ci"] is False
    assert len(bad["suspects"]) == 3
    assert any("KV cache" in s for s in bad["suspects"])


def test_compute_match_is_judged_on_the_ten_percent_rule():
    assert compute_match(1000, 1050)["matched"] is True
    assert compute_match(1000, 1400)["matched"] is False
    assert compute_match(1000, 1400)["relative_gap"] == pytest.approx(400 / 1400)


def test_seed_aggregation_reports_mean_and_sample_std():
    agg = aggregate_seeds([0.5, 0.6, 0.7])
    assert agg.mean == pytest.approx(0.6)
    assert agg.std == pytest.approx(0.1)
    assert "±" in agg.format()


def test_wilson_interval_is_sane():
    from wuding_smc.utils import wilson_interval

    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    assert 0.0 <= lo <= hi <= 1.0
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi > 0.0

def test_bootstrap_ci_brackets_the_mean_and_widens_with_uncertainty():
    from wuding_smc.metrics import bootstrap_ci

    tight = bootstrap_ci([True] * 95 + [False] * 5, n_boot=500, seed=0)
    wide = bootstrap_ci([True] * 55 + [False] * 45, n_boot=500, seed=0)
    assert tight["lo"] <= tight["mean"] <= tight["hi"]
    assert wide["hi"] - wide["lo"] > tight["hi"] - tight["lo"]
    assert abs(tight["mean"] - 0.95) < 1e-9


def test_bootstrap_ci_is_deterministic_for_a_seed():
    from wuding_smc.metrics import bootstrap_ci

    data = [i % 3 != 0 for i in range(60)]
    a = bootstrap_ci(data, n_boot=300, seed=7)
    b = bootstrap_ci(data, n_boot=300, seed=7)
    assert a == b


def test_bootstrap_ci_handles_degenerate_inputs():
    from wuding_smc.metrics import bootstrap_ci

    assert bootstrap_ci([], n_boot=10)["n"] == 0
    perfect = bootstrap_ci([True] * 20, n_boot=200, seed=1)
    assert perfect["lo"] == perfect["hi"] == 1.0
