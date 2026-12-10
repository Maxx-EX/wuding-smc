"""The hardware table is the only thing standing between "it runs" and "it runs 3x slower or NaNs".

Every case here is a card somebody actually rents or owns. No GPU is required: the CUDA surface
torch exposes is small enough to fake, which is the point — these decisions must be testable on
CI, where there is no card at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wuding_smc.hardware import (  # noqa: E402
    AMP_BF16, AMP_FP16, memory_budget, resolve, with_amp,
)


class _Props:
    def __init__(self, total: int) -> None:
        self.total_memory = total


class _Cuda:
    def __init__(self, cc, bf16, name="fake", total=24 * 2**30) -> None:
        self._cc = cc
        self._bf16 = bf16
        self._name = name
        self._total = total

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return 1

    def get_device_capability(self, index: int = 0):
        return self._cc

    def get_device_name(self, index: int = 0) -> str:
        return self._name

    def get_device_properties(self, index: int = 0):
        return _Props(self._total)

    def is_bf16_supported(self) -> bool:
        return self._bf16


class _Backends:
    class mps:
        @staticmethod
        def is_available() -> bool:
            return False


class FakeTorch:
    bfloat16, float16, float32 = "bf16", "fp16", "fp32"

    def __init__(self, cc=(8, 9), bf16=True, name="fake", total=24 * 2**30) -> None:
        self.cuda = _Cuda(cc, bf16, name, total)
        self.backends = _Backends()
        self.xpu = None


def test_ampere_uses_bf16_and_needs_no_scaler():
    plan = resolve(torch=FakeTorch(cc=(8, 6), bf16=True, name="NVIDIA A10"))
    assert plan.amp == AMP_BF16
    assert plan.scaler is False  # bf16 has fp32's exponent range; a scaler would only add noise
    assert plan.attn == "sdpa"
    assert plan.tf32 is True
    assert (plan.cc, plan.vram_gb) == ((8, 6), 24.0)


def test_ada_4090_also_takes_bf16():
    plan = resolve(torch=FakeTorch(cc=(8, 9), bf16=True, name="NVIDIA GeForce RTX 4090", total=24 * 2**30))
    assert plan.amp == AMP_BF16 and plan.attn == "sdpa"


def test_ampere_without_bf16_falls_back_to_fp16_and_scales():
    plan = resolve(torch=FakeTorch(cc=(8, 0), bf16=False))
    assert plan.amp == AMP_FP16 and plan.scaler is True


def test_turing_t4_fp16_with_scaler_and_eager_attention():
    plan = resolve(torch=FakeTorch(cc=(7, 5), bf16=False, name="Tesla T4", total=16 * 2**30))
    assert (plan.amp, plan.scaler, plan.attn, plan.tf32) == (AMP_FP16, True, "eager", False)
    assert plan.vram_gb == 16.0


def test_volta_v100_fp16_with_scaler_and_no_quantization():
    plan = resolve(torch=FakeTorch(cc=(7, 0), bf16=False, name="Tesla V100-SXM2-16GB", total=16 * 2**30))
    assert (plan.amp, plan.scaler) == (AMP_FP16, True)
    assert plan.quant is False  # NF4 kernels need sm75; pretending otherwise breaks at load
    assert any("Volta" in note for note in plan.notes)


def test_pascal_p100_stays_float32():
    plan = resolve(torch=FakeTorch(cc=(6, 0), bf16=False, name="Tesla P100"))
    assert plan.amp is None and plan.scaler is False
    assert any("tensor cores" in note for note in plan.notes)


def test_prefer_fp16_overrides_bf16_on_ampere():
    plan = resolve(torch=FakeTorch(cc=(8, 6), bf16=True), prefer_fp16=True)
    assert plan.amp == AMP_FP16 and plan.scaler is True


def test_cpu_plan_is_honest_about_being_a_smoke_path():
    plan = resolve(device="cpu", torch=FakeTorch())
    assert (plan.device, plan.amp, plan.attn, plan.quant) == ("cpu", None, "eager", False)
    assert "not to train a model anyone would use" in plan.describe()


def test_mps_plan_is_float32():
    plan = resolve(device="mps", torch=FakeTorch())
    assert plan.amp is None and plan.attn == "eager" and plan.quant is False


def test_describe_names_the_device_and_the_choices():
    text = resolve(torch=FakeTorch(cc=(8, 6), bf16=True, name="NVIDIA A10")).describe()
    assert "NVIDIA A10" in text and "sm86" in text and "bfloat16" in text and "24.0 GB" in text


def test_with_amp_toggles_the_scaler_with_the_dtype():
    plan = resolve(torch=FakeTorch(cc=(8, 6), bf16=True))
    assert with_amp(plan, AMP_FP16).scaler is True
    assert with_amp(plan, AMP_BF16).scaler is False


def test_memory_budget_flags_a_model_that_cannot_fit():
    plan = resolve(torch=FakeTorch(cc=(8, 6), bf16=True, total=8 * 2**30))
    text = memory_budget(plan, 1_000_000_000, bytes_per_param=16.0)
    assert "does not fit" in text and "8.0 GB" in text


def test_memory_budget_flags_an_8bit_run_as_fitting():
    plan = resolve(torch=FakeTorch(cc=(8, 6), bf16=True, total=24 * 2**30))
    text = memory_budget(plan, 1_000_000_000, bytes_per_param=10.0)
    assert "fits" in text


def test_memory_budget_without_a_vram_reading_says_so():
    plan = resolve(device="cpu", torch=FakeTorch())
    assert "unknown" in memory_budget(plan, 30_000_000)
