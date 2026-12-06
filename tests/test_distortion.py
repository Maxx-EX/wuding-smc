"""Distortion probe (§8.3): psi == 1 gives zero KL, a real twist gives positive KL, and the
gate decides whether a benchmark comparison is admissible at all."""

from __future__ import annotations

import torch

from wuding_smc.distortion import KL_THRESHOLD_NATS, distortion_gate, measure_step_kl, run_distortion_probe
from wuding_smc.potential import IdentityPotential, RuleRelaxationPotential

# The table backend's three tokens, rendered the way a tokenizer would decode them.
_TOKENS = {0: "Step 1: ", 1: "2 + 2 = 4 ", 2: "\\boxed{4}"}


def _decode(ids):
    return "".join(_TOKENS.get(int(i), "?") for i in ids)


def _rule(beta: float) -> RuleRelaxationPotential:
    return RuleRelaxationPotential(decode_fn=_decode, beta=beta)


def _logits(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 5, generator=g) * 2.0


def test_identity_potential_has_zero_kl():
    kl = measure_step_kl(_logits(), [1, 2], IdentityPotential(), step=3,
                         log_psi_prev=torch.zeros(1), support_k=5)
    assert kl < 1e-6  # FP32 residue only


def test_identity_probe_reports_no_adjacent_column(table_backend):
    report = run_distortion_probe(table_backend, IdentityPotential(), [[0], [1]], max_steps=4)
    assert report["n_measurements"] == 8
    assert report["mean_kl"] < 1e-9
    assert report["requires_adjacent_column"] is False


def test_a_real_twist_produces_positive_kl(table_backend):
    report = run_distortion_probe(table_backend, _rule(1.0), [[0], [1]], max_steps=6)
    assert report["n_measurements"] == 12
    assert report["mean_kl"] > 0.0
    assert report["p95_kl"] >= report["mean_kl"]


def test_beta_monotonically_drives_the_shift(table_backend):
    light = run_distortion_probe(table_backend, _rule(0.2), [[0, 1]], max_steps=6)
    heavy = run_distortion_probe(table_backend, _rule(8.0), [[0, 1]], max_steps=6)
    assert heavy["mean_kl"] > light["mean_kl"]
    assert heavy["requires_adjacent_column"] is (heavy["mean_kl"] > KL_THRESHOLD_NATS)


def test_empty_probe_set_is_handled():
    report = run_distortion_probe(None, IdentityPotential(), [], max_steps=4)
    assert report["n_measurements"] == 0
    assert report["mean_kl"] is None


def test_gate_blocks_without_argument_or_quantification():
    gate = distortion_gate({"mean_kl": None, "requires_adjacent_column": False})
    assert gate["comparison_admissible"] is False
    assert gate["verdict"].startswith("BLOCKED")


def test_gate_accepts_an_explicit_argument():
    gate = distortion_gate({"mean_kl": None, "requires_adjacent_column": False},
                           unbiasedness_argument="psi is invariant to word order (§8.3 proof A)")
    assert gate["comparison_admissible"] is True
    assert gate["unbiasedness_argument"] is True


def test_gate_forces_the_psi1_column_when_distortion_is_large():
    gate = distortion_gate({"mean_kl": 0.4, "requires_adjacent_column": True})
    assert gate["comparison_admissible"] is True
    assert gate["requires_adjacent_psi1_column"] is True
    assert "psi==1 column mandatory" in gate["verdict"]


def test_small_distortion_needs_no_extra_column():
    gate = distortion_gate({"mean_kl": 0.01, "requires_adjacent_column": False})
    assert gate["comparison_admissible"] is True
    assert gate["requires_adjacent_psi1_column"] is False
    assert "below threshold" in gate["verdict"]