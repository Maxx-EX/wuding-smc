"""One place that decides how this machine should train, so no other file guesses.

The project has to run on whatever GPU someone actually has: a rented A10, an old V100, a T4 in a
notebook, a 4060 Ti in a desktop, an Apple laptop with MPS, or no GPU at all. Each of those differs
in which half-precision format it can compute in, whether a loss scaler is required, whether
`sdpa` attention is safe, and whether 4-bit quantization exists at all. Getting one of those wrong
does not fail loudly — it produces a run that is 3x slower, or a loss that silently goes NaN an hour
in, or a `RuntimeError` at step 400.

So the decision is made once, here, from the device itself, and printed at the top of every run:

    from wuding_smc.hardware import resolve
    plan = resolve()
    print(plan.describe())
    torch.autocast(plan.device, dtype=plan.torch_dtype(), enabled=plan.amp is not None)

The rules, in one table:

| compute capability | example cards        | matmul dtype | loss scaler | attention | 4-bit |
|--------------------|----------------------|--------------|-------------|-----------|-------|
| >= 8.0             | A10, A100, 4090, 3090| bfloat16     | no          | sdpa      | yes   |
| 7.5                | T4, RTX 2080         | float16      | yes         | eager     | yes   |
| 7.0                | V100                 | float16      | yes         | eager     | no    |
| <= 6.1             | P100, 1080 Ti        | float32      | no          | eager     | no    |
| MPS                | Apple silicon        | float32      | no          | eager     | no    |
| CPU / XPU          | anything             | float32      | no          | eager     | no    |
"""

from __future__ import annotations

from dataclasses import dataclass, replace

# bf16 needs sm80+, and `torch.cuda.is_bf16_supported()` lies on some drivers, so both are checked.
AMP_BF16 = "bfloat16"
AMP_FP16 = "float16"


@dataclass(frozen=True)
class Plan:
    """Everything a training run needs to know about the hardware, decided up front."""

    device: str                 # "cuda" | "mps" | "xpu" | "cpu"
    name: str                   # human-readable device name for logs
    cc: tuple[int, int] | None  # CUDA compute capability, None when not applicable
    vram_gb: float | None       # usable memory, None when unknown
    amp: str | None             # None means plain float32
    scaler: bool                # fp16 without a scaler underflows; bf16 does not need one
    attn: str                   # "sdpa" | "eager"
    quant: bool                 # 4-bit NF4 base weights (bitsandbytes) available
    tf32: bool                  # allowed to use TF32 matmuls on Ampere+
    notes: tuple[str, ...] = ()

    def torch_dtype(self):
        import torch

        return {"bfloat16": torch.bfloat16, "float16": torch.float16, None: torch.float32}[self.amp]

    def describe(self) -> str:
        bits = [f"device {self.device} ({self.name})"]
        if self.cc:
            bits.append(f"sm{self.cc[0]}{self.cc[1]}")
        if self.vram_gb:
            bits.append(f"{self.vram_gb:.1f} GB")
        bits.append(f"matmul {self.amp or 'float32'}")
        bits.append("grad-scaler on" if self.scaler else "no scaler")
        bits.append(f"attention {self.attn}")
        bits.append("4-bit ok" if self.quant else "4-bit unavailable")
        if self.tf32:
            bits.append("tf32 on")
        text = "  ".join(bits)
        if self.notes:
            text += "\n  " + "\n  ".join(self.notes)
        return text


def _capability(torch) -> tuple[int, int] | None:
    try:
        major, minor = torch.cuda.get_device_capability()
        return int(major), int(minor)
    except Exception:
        return None


def _bf16(torch) -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _vram(torch) -> float | None:
    try:
        total = torch.cuda.get_device_properties(0).total_memory
        return total / 2**30
    except Exception:
        return None


def has_quantization(torch) -> bool:
    """bitsandbytes NF4 needs sm75; installing it on a V100 gives ImportError at the first layer."""
    if not (torch.cuda.is_available() and torch.cuda.device_count()):
        return False
    cc = _capability(torch)
    if cc is None or cc < (7, 5):
        return False
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        return False
    return True


def resolve(device: str | None = None, prefer_fp16: bool = False, torch=None) -> Plan:
    """Decide dtype / scaler / attention / quantization for this machine.

    `device` overrides detection. `prefer_fp16` forces fp16 over bf16 on Ampere+, which is worth
    trying when a specific driver's bf16 kernels misbehave (it then also enables the scaler).
    """
    if torch is None:
        import torch as _torch

        torch = _torch

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"

    if device == "cuda" and torch.cuda.is_available():
        cc = _capability(torch)
        name = torch.cuda.get_device_name(0)
        notes: list[str] = []
        if cc is None:
            cc = (0, 0)
        if cc >= (8, 0):
            amp = AMP_FP16 if prefer_fp16 else (AMP_BF16 if _bf16(torch) else AMP_FP16)
            if amp == AMP_BF16:
                notes.append("bf16 matmuls: same range as fp32, so no loss scaler is needed")
                scaler = False
            else:
                notes.append("fp16 matmuls with gradient scaling (bf16 reported unavailable)")
                scaler = True
            attn = "sdpa"
            tf32 = True
        elif cc >= (7, 5):
            amp, scaler, attn, tf32 = AMP_FP16, True, "eager", False
            notes.append("Turing: fp16 tensor cores, no bf16 — gradient scaling is mandatory")
            notes.append("attention stays eager; sdpa's Turing path costs more than it saves at 512 tokens")
        elif cc >= (7, 0):
            amp, scaler, attn, tf32 = AMP_FP16, True, "eager", False
            notes.append("Volta: fp16 tensor cores, no bf16, no 4-bit kernels — master weights stay fp32")
        else:
            amp, scaler, attn, tf32 = None, False, "eager", False
            notes.append(f"sm{cc[0]}{cc[1]} predates tensor cores: float32 is the honest choice")
            notes.append("expect roughly a third of an Ampere card's throughput per parameter")
        plan = Plan(device="cuda", name=name, cc=cc, vram_gb=_vram(torch), amp=amp,
                    scaler=scaler, attn=attn, quant=has_quantization(torch), tf32=tf32,
                    notes=tuple(notes))
        return plan

    if device == "mps":
        return Plan(device="mps", name="Apple silicon (MPS)", cc=None, vram_gb=None, amp=None,
                    scaler=False, attn="eager", quant=False, tf32=False,
                    notes=("MPS autocast is patchy across torch versions, so this runs float32; "
                           "small models are fine, 1B is not",))

    if device == "xpu":
        return Plan(device="xpu", name="Intel XPU", cc=None, vram_gb=None, amp=AMP_BF16,
                    scaler=False, attn="eager", quant=False, tf32=False,
                    notes=("XPU bf16 works on Arc/Max; attention stays eager",))

    return Plan(device="cpu", name="CPU", cc=None, vram_gb=None, amp=None, scaler=False,
                attn="eager", quant=False, tf32=False,
                notes=("no accelerator: the CPU preset exists to prove the chain, not to train a "
                       "model anyone would use",))


def with_amp(plan: Plan, amp: str | None) -> Plan:
    """Force a matmul dtype (used by --prefer-fp16 and by the OOM/NaN retry path)."""
    scaler = amp == AMP_FP16
    return replace(plan, amp=amp, scaler=scaler)


def memory_budget(plan: Plan, params: int, bytes_per_param: float = 16.0) -> str:
    """Rough VRAM estimate for a from-scratch run, printed before the first step.

    AdamW in mixed precision costs ~16 bytes per parameter (fp32 weights + fp32 grads + two fp32
    moments); an 8-bit optimizer halves the moments, which is what makes 1B fit on 24 GB.
    Activations are not modelled here — they depend on batch x sequence length, which the caller
    knows better than this function does.
    """
    state = params * bytes_per_param / 2**30
    if plan.vram_gb is None:
        return (f"~{state:.1f} GB of optimizer/weight state for {params / 1e6:.0f}M parameters "
                f"(activation memory unknown: no VRAM reading)")
    headroom = plan.vram_gb - state
    verdict = "fits" if headroom > 2 else "tight" if headroom > 0 else "does not fit"
    return (f"~{state:.1f} GB of state for {params / 1e6:.0f}M parameters, "
            f"{plan.vram_gb:.1f} GB on the card -> {verdict} with ~{headroom:.1f} GB for activations")
