"""Dialogue context manager (SPEC §9.2).

Three responsibilities, all of them boring on purpose:

* token-budgeted sliding-window trimming,
* multi-turn dialogue state persistence,
* standardized chat-template binding, with a fingerprint that is checked at both training and
  inference time so the two cannot silently diverge.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

__all__ = ["ChatTemplate", "Turn", "DialogueContext"]


@dataclass(frozen=True)
class ChatTemplate:
    """A chat template as data, so a fingerprint can be pinned and compared."""

    name: str = "default"
    system: str | None = None
    prefix: str = "<|user|>\n"
    suffix: str = "<|assistant|>\n"
    turn_sep: str = "\n"

    def fingerprint(self) -> str:
        blob = json.dumps(self.__dict__, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def render(self, turns: Sequence["Turn"], add_generation_prompt: bool = True) -> str:
        parts: list[str] = []
        if self.system:
            parts.append(f"{self.system}{self.turn_sep}")
        for turn in turns:
            tag = self.prefix if turn.role == "user" else "<|assistant|>\n"
            parts.append(f"{tag}{turn.content}{self.turn_sep}")
        text = "".join(parts)
        if add_generation_prompt:
            text += self.suffix if not text.endswith(self.suffix) else ""
        return text


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class DialogueContext:
    """Sliding-window context over a fixed token budget.

    `template` is bound once; `template_fingerprint` is stored in the state file and compared
    on load, which is the cheap guard against training/inference template drift.
    """

    encode: Callable[[str], list[int]]
    decode: Callable[[Sequence[int]], str] | None = None
    template: ChatTemplate = field(default_factory=ChatTemplate)
    max_tokens: int = 512
    reserve_for_generation: int = 128
    turns: list[Turn] = field(default_factory=list)

    # -- state ------------------------------------------------------------------------
    def add_user(self, content: str) -> None:
        self.turns.append(Turn("user", content))

    def add_assistant(self, content: str) -> None:
        self.turns.append(Turn("assistant", content))

    def reset(self) -> None:
        self.turns.clear()

    @property
    def budget(self) -> int:
        return max(1, self.max_tokens - self.reserve_for_generation)

    # -- construction -----------------------------------------------------------------
    def render_messages(self) -> str:
        return self.template.render(self.turns, add_generation_prompt=True)

    def build(self) -> list[int]:
        """Token ids for the current window, oldest turns dropped until the budget fits."""
        working = list(self.turns)
        while True:
            text = self.template.render(working, add_generation_prompt=True)
            ids = self.encode(text)
            if len(ids) <= self.budget or len(working) <= 1:
                if len(ids) > self.budget and working:
                    # single turn still too long: hard truncate from the left, keep the tail
                    ids = ids[-self.budget:]
                return ids
            working = working[1:]

    def trimmed_turns(self) -> int:
        """How many turns the sliding window dropped for the last `build()` call."""
        working = list(self.turns)
        dropped = 0
        while True:
            ids = self.encode(self.template.render(working, add_generation_prompt=True))
            if len(ids) <= self.budget or len(working) <= 1:
                return dropped
            working = working[1:]
            dropped += 1

    # -- persistence ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "template": self.template.__dict__,
            "template_fingerprint": self.template.fingerprint(),
            "max_tokens": self.max_tokens,
            "reserve_for_generation": self.reserve_for_generation,
            "turns": [t.__dict__ for t in self.turns],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("template_fingerprint") != self.template.fingerprint():
            raise ValueError(
                "chat template mismatch: state was written with "
                f"{data.get('template_fingerprint')} but the bound template is "
                f"{self.template.fingerprint()}. Training/inference templates must match (§9.2)."
            )
        self.turns = [Turn(**t) for t in data["turns"]]
        self.max_tokens = data["max_tokens"]
        self.reserve_for_generation = data["reserve_for_generation"]