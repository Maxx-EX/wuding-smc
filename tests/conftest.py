"""Shared fixtures: a tiny reference backbone, an exact distribution oracle, config registry."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wuding_smc.backends import CharTokenizer, TableBackend, ToyGPT, ToyGPTBackend, ToyGPTConfig
from wuding_smc.config import ConfigRegistry


@pytest.fixture(scope="session")
def registry() -> ConfigRegistry:
    return ConfigRegistry.load()


@pytest.fixture(scope="session")
def checkpoint_path() -> Path:
    return ROOT / "checkpoints" / "toy_cot.pt"


@pytest.fixture(scope="session")
def trained_model(checkpoint_path: Path):
    if not checkpoint_path.exists():
        pytest.skip("reference checkpoint not built; run training/train_toy_gpt.py")
    return ToyGPT.load(checkpoint_path)


@pytest.fixture(scope="session")
def trained_tokenizer() -> CharTokenizer:
    path = ROOT / "checkpoints" / "toy_cot.tokenizer.json"
    if not path.exists():
        pytest.skip("reference tokenizer not built; run training/train_toy_gpt.py")
    return CharTokenizer.load(path)


@pytest.fixture()
def toy_model() -> ToyGPT:
    torch.manual_seed(0)
    return ToyGPT(ToyGPTConfig(vocab_size=13, n_layer=2, n_head=2, n_embd=16, block_size=32))


@pytest.fixture()
def toy_backend(toy_model: ToyGPT) -> ToyGPTBackend:
    return ToyGPTBackend(toy_model)


@pytest.fixture()
def toy_tokenizer() -> CharTokenizer:
    return CharTokenizer.from_text("abcd 0123\n=+")


@pytest.fixture()
def table_backend() -> TableBackend:
    """A 3-token Markov chain with an exactly knowable sequence distribution."""
    transition = np.array([
        [0.6, 0.3, 0.1],
        [0.2, 0.5, 0.3],
        [0.1, 0.2, 0.7],
    ])
    return TableBackend(transition)


@pytest.fixture()
def healthy_table_backend() -> TableBackend:
    """A chain with heterogeneous row entropy: weights genuinely differentiate, ESS dips and
    recovers, so Gate 1 dynamics can actually be observed. Verified: trigger rate ~0.25."""
    transition = np.array([
        [0.80, 0.10, 0.10],
        [0.50, 0.30, 0.20],
        [0.10, 0.10, 0.80],
    ])
    return TableBackend(transition)


@pytest.fixture()
def sharp_table_backend() -> TableBackend:
    """A peaked chain, so weights differentiate and resampling actually fires."""
    transition = np.array([
        [0.95, 0.04, 0.01],
        [0.02, 0.96, 0.02],
        [0.01, 0.03, 0.96],
    ])
    return TableBackend(transition)


def decode_ids(ids) -> str:
    return "".join(chr(int(i) + 97) if 0 <= int(i) < 26 else " " for i in ids)