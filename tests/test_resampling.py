"""Resampling, ESS and the weight-reset rule (§2.5)."""

from __future__ import annotations

import math

import pytest
import torch

from wuding_smc.resampling import (
    ess_from_logw,
    multinomial_resample,
    resample,
    resample_triggered,
    reset_log_weights,
    systematic_resample,
)
from wuding_smc.utils import normalized_weights, set_seed


def test_systematic_resample_is_a_permutation_of_the_weight_mass():
    gen = set_seed(0)
    w = torch.tensor([0.1, 0.2, 0.3, 0.4])
    idx = systematic_resample(w, gen)
    assert idx.shape == (4,)
    assert idx.min() >= 0 and idx.max() <= 3
    counts = torch.bincount(idx, minlength=4).float() / 4
    # with four particles and these weights the counts are close to the weights
    assert torch.allclose(counts, w, atol=0.13)


def test_systematic_resample_never_uses_zero_weight_particles():
    gen = set_seed(1)
    w = torch.tensor([0.5, 0.5, 0.0, 0.0])
    for _ in range(50):
        idx = systematic_resample(w, gen)
        assert set(idx.tolist()).issubset({0, 1})


def test_systematic_resample_has_lower_variance_than_multinomial():
    w = torch.tensor([0.7, 0.3])
    gen_sys = set_seed(2)
    gen_mul = set_seed(2)
    sys_counts, mul_counts = [], []
    for _ in range(200):
        sys_counts.append((systematic_resample(w, gen_sys) == 0).sum().item())
        mul_counts.append((multinomial_resample(w, gen_mul) == 0).sum().item())
    var_sys = torch.tensor(sys_counts, dtype=torch.float32).var().item()
    var_mul = torch.tensor(mul_counts, dtype=torch.float32).var().item()
    assert var_sys <= var_mul + 1e-6


def test_resample_methods_are_unbiased_in_expectation():
    w = torch.tensor([0.6, 0.3, 0.1])
    n = w.numel()
    gen = set_seed(3)
    total = torch.zeros(n)
    trials = 3000
    for _ in range(trials):
        idx = systematic_resample(w, gen)
        total += torch.bincount(idx, minlength=n).float()
    empirical = total / (trials * n)
    assert torch.allclose(empirical, w, atol=0.02)


def test_ess_uniform_equals_n_and_single_spike_equals_one():
    n = 8
    uniform = torch.full((n,), -math.log(n))
    assert ess_from_logw(uniform).item() == pytest.approx(n, rel=1e-5)
    spike = torch.tensor([0.0] + [-50.0] * (n - 1))
    assert ess_from_logw(spike).item() == pytest.approx(1.0, rel=1e-3)


def test_ess_is_invariant_to_log_weight_shift():
    logw = torch.tensor([-1.0, -2.0, -0.5, -3.0])
    assert ess_from_logw(logw).item() == pytest.approx(
        ess_from_logw(logw + 100.0).item(), rel=1e-6)


def test_reset_gives_exactly_uniform_weights_in_fp32():
    reset = reset_log_weights(8)
    assert reset.dtype == torch.float32
    assert torch.allclose(reset, torch.full((8,), -math.log(8)), atol=1e-7)
    assert torch.allclose(reset.exp().sum(), torch.tensor(1.0), atol=1e-6)


def test_trigger_threshold_behaviour():
    n = 8
    tau = 0.5
    assert resample_triggered(torch.full((n,), -math.log(n)), tau, n) is False
    assert resample_triggered(torch.tensor([0.0] + [-30.0] * (n - 1)), tau, n) is True
    # N = 1 never triggers, regardless of the weights
    assert resample_triggered(torch.tensor([0.0]), tau, 1) is False


def test_degenerate_weights_do_not_crash():
    idx = systematic_resample(torch.zeros(4))
    assert idx.shape == (4,)
    idx = multinomial_resample(torch.zeros(4))
    assert idx.shape == (4,)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        resample(torch.ones(4), method="residual")


def test_normalized_weights_survive_extreme_log_weights():
    logw = torch.tensor([-1e9, -1e9 + 1e-3, -1e9])
    w = normalized_weights(logw)
    assert torch.isfinite(w).all()
    assert w.sum().item() == pytest.approx(1.0, rel=1e-6)