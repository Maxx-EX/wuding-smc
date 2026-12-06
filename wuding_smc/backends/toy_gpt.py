"""A small but real GPT backbone that runs on CPU and can be trained from scratch.

This is the self-contained reference model of the repository: it is what makes the whole
SMC stack testable end to end without a GPU or a downloaded checkpoint. It is a plain
decoder-only transformer (pre-LN, learned positional embeddings, GQA-free MHA) with an
explicit KV cache that supports index reordering and duplication — the two cache
operations resampling actually needs.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Backend, LogitsOut

__all__ = ["ToyGPTConfig", "ToyGPT", "ToyGPTBackend", "CharTokenizer"]


# --------------------------------------------------------------------------------------
# tokenizer (character level — deterministic, dependency free, §9.1 allows reusing the
# official tokenizer for real backbones; this one exists only for the reference model)
# --------------------------------------------------------------------------------------
class CharTokenizer:
    def __init__(self, vocab: list[str]):
        self.itos = list(vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, strict: bool = False) -> list[int]:
        if strict:
            return [self.stoi[ch] for ch in text]
        unk = self.stoi.get("\u2047", 0)
        return [self.stoi.get(ch, unk) for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.itos}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["vocab"])


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
@dataclass
class ToyGPTConfig:
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 96
    block_size: int = 256
    dropout: float = 0.0
    tie_weights: bool = True


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ToyGPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor] | None = None):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        Tk = k.size(2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if T > 1:
            offset = Tk - T
            mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(diagonal=offset)
            att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.dropout > 0:
            att = F.dropout(att, self.dropout, self.training)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_cache


class MLP(nn.Module):
    def __init__(self, cfg: ToyGPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def forward(self, x):
        x = F.gelu(self.fc(x))
        if self.dropout > 0:
            x = F.dropout(x, self.dropout, self.training)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, cfg: ToyGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cache=None):
        attn_out, new_cache = self.attn(self.ln1(x), cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class ToyGPT(nn.Module):
    def __init__(self, cfg: ToyGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        position_offset: int | None = None,
        all_positions: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Returns (logits, new caches, last hidden state [B,D]).

        `all_positions=True` returns logits for every position ([B,T,V]) — used by training;
        the generation path keeps the cheaper last-position-only variant.
        """
        B, T = idx.shape
        if position_offset is None:
            position_offset = caches[0][0].size(2) if caches else 0
        pos = torch.arange(position_offset, position_offset + T, device=idx.device)
        if pos.max().item() >= self.cfg.block_size:
            raise ValueError(
                f"sequence length {pos.max().item() + 1} exceeds block_size {self.cfg.block_size}"
            )
        x = self.wte(idx) + self.wpe(pos).unsqueeze(0)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, None if caches is None else caches[i])
            new_caches.append(cache)
        x = self.ln_f(x)
        hidden = x[:, -1]
        logits = self.lm_head(x) if all_positions else self.lm_head(hidden)
        return logits, new_caches, hidden

    # -- persistence ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "ToyGPT":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(ToyGPTConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


# --------------------------------------------------------------------------------------
# backend adapter
# --------------------------------------------------------------------------------------
class ToyGPTBackend:
    """SMC-facing adapter: batch-of-particles KV cache with reorder / duplicate / truncate."""

    eos_token_id: int | None = None
    pad_token_id: int | None = None

    def __init__(self, model: ToyGPT, eos_token_id: int | None = None,
                 pad_token_id: int | None = None, dtype: torch.dtype = torch.float32):
        self.model = model.eval()
        self.vocab_size = model.cfg.vocab_size
        self.hidden_size = model.cfg.n_embd
        self.n_layers = model.cfg.n_layer
        self.n_kv_heads = model.cfg.n_head
        self.head_dim = model.cfg.n_embd // model.cfg.n_head
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id if pad_token_id is not None else eos_token_id
        self.dtype = dtype
        self._caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    # -- forward ----------------------------------------------------------------------
    def prefill(self, input_ids: torch.Tensor) -> LogitsOut:
        if input_ids.dim() != 2:
            raise ValueError("prefill expects [B, T]")
        with torch.no_grad():
            logits, caches, hidden = self.model(input_ids, None)
        self._caches = caches
        return LogitsOut(logits.to(self.dtype), hidden)

    def step(self, tokens: torch.Tensor) -> LogitsOut:
        if tokens.dim() != 1:
            raise ValueError("step expects [B]")
        if self._caches is None:
            raise RuntimeError("call prefill() before step()")
        with torch.no_grad():
            logits, caches, hidden = self.model(tokens.unsqueeze(1), self._caches)
        self._caches = caches
        return LogitsOut(logits.to(self.dtype), hidden)

    # -- cache manipulation -----------------------------------------------------------
    def reorder(self, order: torch.Tensor) -> None:
        if self._caches is None:
            return
        idx = order.to(torch.long)
        self._caches = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in self._caches]

    def truncate(self, length: int) -> None:
        if self._caches is None:
            return
        self._caches = [(k[:, :, :length], v[:, :, :length]) for k, v in self._caches]

    def clone(self) -> "ToyGPTBackend":
        new = ToyGPTBackend(self.model, self.eos_token_id, self.pad_token_id, self.dtype)
        if self._caches is not None:
            new._caches = [(k.clone(), v.clone()) for k, v in self._caches]
        return new

    def cache_len(self) -> int:
        if not self._caches:
            return 0
        return self._caches[0][0].size(2)

    def num_parameters(self) -> int:
        return self.model.num_parameters()

    def kv_bytes(self) -> int:
        """Actual KV bytes currently held (diagnostic for §6.1 / §7.3)."""
        if not self._caches:
            return 0
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size()
                   for k, v in self._caches)

    def snapshot_state(self) -> list[dict[str, Any]]:
        return [{"k": k.clone(), "v": v.clone()} for k, v in (self._caches or [])]