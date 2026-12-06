"""Model backends.

`ToyGPTBackend` is the reference CPU backbone used by the test suite and the bundled demo.
`TableBackend` is a distribution oracle for the statistical correctness tests.
`HFBackend` wraps a real Hugging Face causal LM (Qwen2.5 / Llama family) and is only imported
when a real checkpoint is loaded — it needs `transformers` and, for 4-bit weights, `bitsandbytes`.
"""

from __future__ import annotations

from .base import Backend, LogitsOut
from .table import TableBackend
from .toy_gpt import CharTokenizer, ToyGPT, ToyGPTBackend, ToyGPTConfig
from .hf import HFBackend

__all__ = [
    "Backend",
    "HFBackend",
    "LogitsOut",
    "TableBackend",
    "ToyGPT",
    "ToyGPTBackend",
    "ToyGPTConfig",
    "CharTokenizer",
    "load_hf_backend",
]


def load_hf_backend(*args, **kwargs):
    """Lazy entry point so importing the package never requires transformers."""
    from .hf import HFBackend

    return HFBackend(*args, **kwargs)