"""Rule-based verifier: Family A additive score, Family B veto, ranking-only semantics (§8.4)."""

from __future__ import annotations

import pytest
import torch

from wuding_smc.verifier import TrajectoryVerifier, VerifierConfig, rank_and_select

GOOD = "Step 1: 3 + 4 = 7\nStep 2: 7 is the total\n\\boxed{7}"


@pytest.fixture()
def verifier() -> TrajectoryVerifier:
    return TrajectoryVerifier(VerifierConfig())


def test_clean_trajectory_scores_full_marks(verifier):
    result = verifier.score(GOOD)
    assert result.family_a_score == pytest.approx(1.0)
    assert result.hard_error is False
    assert result.score == pytest.approx(1.0)


def test_missing_answer_marker_costs_its_weight(verifier):
    text = "Step 1: 3 + 4 = 7\nStep 2: 7 is the total"
    result = verifier.score(text)
    assert result.family_a_score == pytest.approx(0.6)
    assert result.score == pytest.approx(0.6)


def test_unbalanced_delimiter_is_penalised(verifier):
    text = "Step 1: (3 + 4 = 7\nStep 2: total\n\\boxed{7}"
    result = verifier.score(text)
    assert result.family_a_score == pytest.approx(0.8)


def test_arithmetic_error_is_a_hard_veto(verifier):
    text = "Step 1: 3 + 4 = 8\nStep 2: total\n\\boxed{8}"
    result = verifier.score(text)
    assert result.hard_error is True
    assert result.score == pytest.approx(-1.0)
    assert result.score < 0.0


def test_chained_equality_must_propagate(verifier):
    ok = verifier.score("Step 1: 2 + 3 = 5 = 5\nStep 2: total\n\\boxed{5}")
    assert ok.hard_error is False
    bad = verifier.score("Step 1: 2 + 3 = 5 = 6\nStep 2: total\n\\boxed{6}")
    assert bad.hard_error is True


def test_dangling_operator_fails_termination(verifier):
    text = "Step 1: 3 + 4 = 7\nStep 2: 7 +"
    result = verifier.score(text)
    term = [r for r in result.rules if r.name == "clean_termination"][0]
    assert term.passed is False


def test_non_contiguous_step_numbers_fail(verifier):
    text = "Step 1: 3 + 4 = 7\nStep 3: total\n\\boxed{7}"
    result = verifier.score(text)
    numbering = [r for r in result.rules if r.name == "step_numbering_continuity"][0]
    assert numbering.passed is False


def test_unnumbered_text_cannot_violate_continuity(verifier):
    result = verifier.score("3 + 4 = 7 so the total is 7 \\boxed{7}")
    numbering = [r for r in result.rules if r.name == "step_numbering_continuity"][0]
    assert numbering.passed is True


def test_magnitude_flag_is_advisory_only(verifier):
    text = "Step 1: 2000000000000 + 1 = 2000000000001\nStep 2: total\n\\boxed{2000000000001}"
    result = verifier.score(text)
    advisory = [r for r in result.rules if r.name == "unit_magnitude_sanity"][0]
    assert advisory.passed is False
    assert result.hard_error is False
    assert result.score > 0


def test_symbolic_equations_are_skipped_not_vetoed(verifier):
    text = "Step 1: x + 2 = 5\nStep 2: x = 3\n\\boxed{3}"
    result = verifier.score(text)
    assert result.hard_error is False


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        VerifierConfig.from_yaml({"family_a": {"a": {"weight": 0.5}, "b": {"weight": 0.2}}})


def test_config_loads_from_repository_yaml(registry):
    cfg = VerifierConfig.from_yaml(registry.verifier_yaml)
    assert cfg.weights["answer_marker_present"] == 0.4
    assert cfg.veto_floor == -1.0
    assert "equation_consistency" in cfg.hard_errors


def test_selection_is_ranking_only_with_declared_tie_breaks():
    scores = [0.8, 0.8, 0.8]
    logw = torch.tensor([-1.0, -0.5, -2.0])
    # equal scores -> higher weight wins (index 1)
    assert rank_and_select(scores, logw) == 1
    # equal weight too -> lowest index wins
    assert rank_and_select([0.5, 0.5], torch.tensor([-1.0, -1.0])) == 0
    # a vetoed particle never wins, even with the highest weight
    assert rank_and_select([-1.0, 0.6], torch.tensor([0.0, -10.0])) == 1


def test_score_is_deterministic(verifier):
    assert verifier.score(GOOD).as_dict() == verifier.score(GOOD).as_dict()