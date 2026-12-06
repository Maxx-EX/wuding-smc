"""Config, reproducibility registry and the numerical rules of §2.4 / §6.1."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import yaml

from wuding_smc.config import CONFIG_FILES, ConfigRegistry, DecodeSpec


def test_registry_hashes_are_stable_short_shas(registry):
    hashes = registry.hashes
    assert set(hashes) == {"decoding", "verifier", "mmlu_stem", "distortion_probe", "seeds"}
    for value in hashes.values():
        assert re.fullmatch(r"[0-9a-f]{12}", value)
    # reloading must produce identical hashes
    assert ConfigRegistry.load().hashes == hashes


def test_header_carries_every_config_revision_and_run_shape(registry):
    header = registry.header()
    assert header.count("@") == 5
    assert "configs:" in header and "seeds: N=" in header
    for key in ("temperature=", "L_max=", "N_particles="):
        assert key in header


def test_config_drift_is_detected(registry, tmp_path):
    expected = dict(registry.hashes)
    expected["decoding"] = "000000000000"
    with pytest.raises(RuntimeError, match="config drift"):
        registry.assert_frozen(expected)
    registry.assert_frozen(registry.hashes)  # no drift, no raise


def test_decoding_spec_parses_declared_values(registry):
    spec = registry.decoding
    assert spec.n_particles == 8
    assert spec.ess_tau == 0.5
    assert spec.resample_method == "systematic"
    assert spec.weight_dtype == "fp32"
    assert spec.top_k is None and spec.top_p == 1.0
    assert spec.phase == "1"
    assert spec.potential.kind == "identity"


def test_fp16_weight_accumulation_is_rejected():
    raw = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "decoding.yaml")
                         .read_text(encoding="utf-8"))
    raw["precision"]["weight_accumulation"] = "fp16"
    with pytest.raises(ValueError, match="weight_accumulation must be fp32"):
        DecodeSpec.from_dict(raw)


def test_twisted_potential_requires_phase_2b(registry):
    with pytest.raises(ValueError):
        registry.decoding.replace(potential=type(registry.decoding.potential)(
            kind="rule_relaxation", signal_source_declared=True))


def test_twisted_potential_requires_declared_signal_source(registry):
    with pytest.raises(ValueError, match="signal_source_declared"):
        registry.decoding.replace(
            phase="2b",
            potential=type(registry.decoding.potential)(kind="rule_relaxation",
                                                       signal_source_declared=False),
        )


def test_phase_2b_with_declared_source_is_accepted(registry):
    spec = registry.decoding.replace(
        phase="2b",
        potential=type(registry.decoding.potential)(kind="rule_relaxation",
                                                   signal_source_declared=True),
    )
    assert spec.potential.kind == "rule_relaxation"


@pytest.mark.parametrize("tau", [0.0, -0.1, 1.5])
def test_ess_threshold_bounds(registry, tau):
    with pytest.raises(ValueError, match="ess_threshold_tau"):
        registry.decoding.replace(ess_tau=tau)


def test_resampling_disabled_at_n1(registry):
    spec = registry.decoding.replace(n_particles=1)
    assert spec.resampling_active is False
    assert registry.decoding.resampling_active is True


def test_mmlu_stem_split_is_the_pinned_18(registry):
    subjects = registry.mmlu_subjects
    assert len(subjects) == 18
    assert len(set(subjects)) == 18
    cfg = registry.raw["mmlu_stem.yaml"]
    assert cfg["count"] == 18
    assert cfg["lm_eval_version"] != "TODO"


def test_distortion_probe_is_frozen_at_1000(registry):
    probes = registry.probe_set
    assert len(probes) == 1000
    ids = {p["id"] for p in probes}
    assert len(ids) == 1000
    assert all(p["seed"] == 20261206 for p in probes)
    assert all(len(p["prompt"]) > 10 for p in probes)
    # diversity of the probe set: at least a handful of distinct families
    assert len({p["family"] for p in probes}) >= 10


def test_verifier_weights_sum_to_one(registry):
    fam_a = registry.verifier_yaml["family_a"]
    total = sum(v["weight"] for v in fam_a.values())
    assert math.isclose(total, 1.0, abs_tol=1e-9)
    assert fam_a["answer_marker_present"]["weight"] == 0.4


def test_kv_cache_formula_matches_spec_table(registry):
    spec = registry.decoding
    # Qwen2.5-1.5B: L=28, H_kv=2, d_head=128, ctx=512, fp16 -> ~14.7 MB (spec says ~15 MB)
    qwen = spec.kv_bytes_per_sequence(28, 2, 128, 512)
    assert 14_000_000 < qwen < 15_500_000
    # Llama 3.2-1B: L=16, H_kv=8, d_head=64, ctx=512 -> ~16.8 MB (spec says ~17 MB)
    llama = spec.kv_bytes_per_sequence(16, 8, 64, 512)
    assert 16_000_000 < llama < 17_500_000
    # hypothetical non-GQA 32-layer: 268 MB
    dense = spec.kv_bytes_per_sequence(32, 32, 128, 512)
    assert 260_000_000 < dense < 275_000_000


def test_lazy_copy_only_above_quantified_thresholds(registry):
    spec = registry.decoding
    assert spec.lazy_copy_triggered(1.5e9, 512) is False      # 1B / ctx 512 / N=8
    assert spec.lazy_copy_triggered(7e9, 512) is True         # model size trigger
    assert spec.lazy_copy_triggered(1.5e9, 2048) is True      # context trigger
    assert spec.replace(n_particles=32).lazy_copy_triggered(1.5e9, 512) is True


def test_all_five_config_files_exist(registry):
    for name in CONFIG_FILES:
        assert (registry.root / name).exists()