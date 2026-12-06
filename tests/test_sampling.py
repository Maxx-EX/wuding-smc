"""Sampling over the retained support and FP32 log-probability recomputation (§2.4)."""

from __future__ import annotations

import math

import pytest
import torch

from wuding_smc.utils import (
    gather_logprob,
    normalized_weights,
    retained_support_mask,
    sample_uniform_support,
    sample_with_logprob,
    set_seed,
)


def _logits(n: int = 1, vocab: int = 10) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(n, vocab, dtype=torch.float16)  # deliberately fp16 input


def test_support_mask_top_k_keeps_exactly_k_tokens():
    logits = _logits(2, 10).float()
    mask = retained_support_mask(logits, top_k=3)
    assert mask.sum(dim=1).tolist() == [3, 3]
    # the kept tokens are the three largest
    top3 = torch.topk(logits, 3, dim=-1).indices
    for row in range(2):
        assert set(top3[row].tolist()) == set(mask[row].nonzero().flatten().tolist())


def test_support_mask_top_p_is_a_nucleus():
    logits = _logits(1, 10).float()
    mask = retained_support_mask(logits, top_p=0.8)
    probs = torch.softmax(logits, dim=-1)
    mass = probs[mask].sum().item()
    assert 0.8 - 1e-6 <= mass <= 1.0
    # never empty
    assert mask.sum().item() >= 1


def test_full_support_when_truncation_disabled():
    logits = _logits(1, 10).float()
    assert retained_support_mask(logits, top_k=None, top_p=1.0).all()


def test_sampled_tokens_always_inside_the_support():
    logits = _logits(64, 50)
    gen = set_seed(0)
    mask = retained_support_mask(logits.float(), top_k=5)
    tokens, _ = sample_with_logprob(logits, generator=gen, top_k=5)
    for i in range(tokens.numel()):
        assert mask[i, tokens[i]].item() is True


def test_logprob_is_fp32_and_matches_manual_softmax():
    logits = _logits(3, 8)
    gen = set_seed(1)
    tokens, lp = sample_with_logprob(logits, generator=gen, temperature=0.7)
    assert lp.dtype == torch.float32
    manual = torch.log_softmax(logits.float() / 0.7, dim=-1)
    expected = manual.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp, expected, atol=1e-6)


def test_gather_logprob_path_covers_full_vocab_and_nucleus():
    logits = _logits(2, 7)
    tokens = torch.tensor([0, 6])
    full = gather_logprob(logits, tokens)
    manual = torch.log_softmax(logits.float(), dim=-1)
    assert torch.allclose(full, manual.gather(-1, tokens.unsqueeze(-1)).squeeze(-1), atol=1e-6)

    nucleus = gather_logprob(logits, tokens, top_p=0.5)
    assert nucleus.dtype == torch.float32
    assert torch.isfinite(nucleus).all()


def test_temperature_changes_the_distribution_not_the_support():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    gen = set_seed(2)
    cold, _ = sample_with_logprob(logits, generator=gen, temperature=0.1)
    gen2 = set_seed(2)
    hot, _ = sample_with_logprob(logits, generator=gen2, temperature=5.0)
    assert cold.item() == 0  # essentially greedy when cold
    assert 0 <= hot.item() < 4


def test_invalid_temperature_raises():
    with pytest.raises(ValueError):
        sample_with_logprob(torch.zeros(1, 3), temperature=0.0)


def test_uniform_support_proposal_is_uniform_and_reports_log_q():
    logits = torch.randn(1, 5)
    gen = set_seed(3)
    tokens, log_q = sample_uniform_support(logits, generator=gen)
    assert tokens.numel() == 1
    assert log_q.item() == pytest.approx(-math.log(5), rel=1e-6)  # log q for uniform support

    gen = set_seed(3)
    draws = torch.cat([sample_uniform_support(logits, generator=gen)[0] for _ in range(400)])
    counts = torch.bincount(draws, minlength=5).float() / draws.numel()
    assert torch.allclose(counts, torch.full((5,), 0.2), atol=0.08)


def test_normalized_weights_are_a_distribution():
    w = normalized_weights(torch.tensor([-2.0, -1.0, 0.0]))
    assert w.sum().item() == pytest.approx(1.0, rel=1e-6)
    assert w[2] > w[1] > w[0]