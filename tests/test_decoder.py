"""Decoder behaviour: N=1 degeneracy, resampling reset, streaming, router, diversity, Gate 1."""

from __future__ import annotations

import pytest
import torch

from wuding_smc.config import DecodeSpec
from wuding_smc.decoder import SMCDecoder
from wuding_smc.diagnostics import Diagnostics, StepRecord, gate1_machine_dynamics, streaming_divergence
from wuding_smc.diversity import DiversityFilter, inter_particle_diversity, jaccard_similarity
from wuding_smc.router import GenerationRouter


def test_n1_disables_resampling_and_degenerates_to_sampling(sharp_table_backend, registry):
    spec = registry.decoding.replace(n_particles=1, max_new_tokens=6)
    out = SMCDecoder(sharp_table_backend, spec, record_snapshots=False).generate([0], seed=0)
    assert out.n_particles == 1
    assert out.diagnostics.trigger_count() == 0
    assert all(abs(s.ess - 1.0) < 1e-6 for s in out.diagnostics.steps)
    assert len(out.tokens) <= 6


def test_particle_count_and_shapes(sharp_table_backend, registry):
    spec = registry.decoding.replace(n_particles=5, max_new_tokens=7)
    out = SMCDecoder(sharp_table_backend, spec, record_snapshots=False).generate([0], seed=1)
    assert out.particle_tokens.shape == (5, 7)
    assert out.log_weights.shape == (5,)
    assert out.particle_lengths.shape == (5,)
    assert out.log_weights.dtype == torch.float32


def test_weight_reset_after_resampling_keeps_weights_normalized(healthy_table_backend, registry):
    spec = registry.decoding.replace(n_particles=8, max_new_tokens=60)
    out = SMCDecoder(healthy_table_backend, spec, record_snapshots=False).generate([0], seed=2)
    triggers = out.diagnostics.trigger_count()
    assert triggers > 0, "the sharp oracle should force at least one resampling event"
    assert torch.isfinite(out.log_weights).all()
    from wuding_smc.utils import normalized_weights

    assert normalized_weights(out.log_weights).sum().item() == pytest.approx(1.0, rel=1e-5)


def test_resampling_fires_only_below_tau(sharp_table_backend, registry):
    spec = registry.decoding.replace(n_particles=8, max_new_tokens=20)
    out = SMCDecoder(sharp_table_backend, spec, record_snapshots=False).generate([0], seed=3)
    for step in out.diagnostics.steps:
        if step.resampled:
            assert step.ess < spec.ess_tau * spec.n_particles


def test_streaming_never_claims_to_be_the_final_sequence(sharp_table_backend, registry):
    spec = registry.decoding.replace(n_particles=8, max_new_tokens=16)
    out = SMCDecoder(sharp_table_backend, spec, record_snapshots=False).generate([0], seed=4)
    diag = out.diagnostics
    assert len(diag.stream_tokens) == len(diag.steps)
    rate = diag.streaming_divergence_rate()
    assert 0.0 <= rate <= 1.0
    assert rate == pytest.approx(streaming_divergence(diag.stream_tokens, diag.selected_tokens))


def test_output_lock_policy_returns_the_committed_stream(sharp_table_backend, registry):
    spec = registry.decoding.replace(
        n_particles=8, max_new_tokens=12,
        streaming=type(registry.decoding.streaming)(enabled=True, policy="output_lock",
                                                    log_divergence=True),
    )
    out = SMCDecoder(sharp_table_backend, spec, record_snapshots=False).generate([0], seed=5)
    assert out.tokens == out.diagnostics.stream_tokens
    assert out.diagnostics.streaming_divergence_rate() == 0.0
    assert out.diagnostics.lock_deviation >= 0


def test_router_max_weight_matches_argmax(table_backend, registry):
    spec = registry.decoding.replace(n_particles=6, max_new_tokens=5, router=type(
        registry.decoding.router)(mode="max_weight", top_k=6))
    out = SMCDecoder(table_backend, spec, record_snapshots=False).generate([0], seed=6)
    assert out.selected_index == int(torch.argmax(out.log_weights).item())
    assert out.tokens == out.particle_tokens[out.selected_index].tolist()


def test_router_top_k_and_weighted_fusion(table_backend, registry):
    spec = registry.decoding.replace(n_particles=6, max_new_tokens=5, router=type(
        registry.decoding.router)(mode="top_k", top_k=3))
    out = SMCDecoder(table_backend, spec, record_snapshots=False).generate([0], seed=7)
    assert len(out.candidates) == 3   # top_k mode exposes exactly k candidate branches
    weights = [c["weight"] for c in out.candidates]
    assert weights == sorted(weights, reverse=True)
    assert out.selected_index == out.candidates[0]["index"]

    spec_f = registry.decoding.replace(n_particles=6, max_new_tokens=5, router=type(
        registry.decoding.router)(mode="weighted_fusion", top_k=6))
    fused = SMCDecoder(table_backend, spec_f, record_snapshots=False).generate([0], seed=7)
    assert fused.selected_index == -1
    # every fused token must be supported by at least one particle sharing the prefix
    for pos, token in enumerate(fused.tokens):
        assert any(seq[pos] == token for seq in
                   [row.tolist() for row in fused.particle_tokens] if len(seq) > pos)


def test_router_rejects_unknown_mode():
    with pytest.raises(ValueError):
        GenerationRouter(mode="beam_but_worse")


def test_diversity_metrics_and_post_hoc_filter():
    a = [1, 2, 3, 4, 5, 6]
    b = [1, 2, 3, 4, 5, 6]
    c = [9, 8, 7, 6, 5, 4]
    assert jaccard_similarity(a, b, 3) == 1.0
    assert jaccard_similarity(a, c, 3) < 0.2
    assert inter_particle_diversity([a, b, c], 3) < inter_particle_diversity([a, c], 3)

    flt = DiversityFilter(metric="ngram", n=3, threshold=0.9)
    kept = flt.filter([a, b, c])
    assert kept == [0, 2], "the duplicate must be filtered, the distinct one kept"


def test_diversity_filter_always_keeps_the_first_candidate():
    flt = DiversityFilter(threshold=0.1)
    assert flt.filter([[1, 2, 3], [1, 2, 4]])[0] == 0


def test_gate1_accepts_a_healthy_run(healthy_table_backend, registry):
    spec = registry.decoding.replace(n_particles=8, max_new_tokens=60)
    out = SMCDecoder(healthy_table_backend, spec, record_snapshots=False).generate([0], seed=8)
    report = gate1_machine_dynamics(out.diagnostics)
    assert set(report) >= {"trigger_rate", "dipped_below_half", "recovered_above_half", "passed"}
    assert report["passed"], report["failures"]
    assert 0.05 <= report["trigger_rate"] <= 0.50


def test_gate1_rejects_a_run_without_weight_dynamics(registry):
    diag = Diagnostics(n_particles=8, tau=0.5)
    for t in range(20):
        diag.steps.append(StepRecord(t=t, ess=8.0, resampled=False, n_active=8,
                                     best_index=0, n_distinct_prefixes=8, max_weight=0.125))
    report = gate1_machine_dynamics(diag)
    assert report["passed"] is False
    assert any("trigger rate" in f for f in report["failures"])


def test_snapshot_system_forward_backward_and_reset(table_backend, registry):
    from wuding_smc.particles import ParticlePool

    pool = ParticlePool(3, 5, pad_id=0)
    for t in range(3):
        pool.append(t, torch.tensor([t, t + 1, t + 2]))
        pool.snapshot(t)
    assert pool.forward().step == 2
    assert pool.backward().step == 1
    restored = pool.reset_to(0)
    assert restored.tokens[:, 0].tolist() == [0, 1, 2]
    assert pool.lengths.tolist() == [1, 1, 1]