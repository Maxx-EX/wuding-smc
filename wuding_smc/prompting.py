"""The prompt contract between training and evaluation (SPEC §9.2, extended).

Training builds `prompt_ids + completion_ids`; evaluation builds `prompt_ids` and samples the
completion. If those two disagree by a single token — a chat template, a trailing space, a system
message — the model is being evaluated off-distribution and every number is quietly wrong. This
module makes the format a *recorded artifact*:

* `PromptFormat` is a small frozen dataclass: mode (`chat` / `raw`), system message, and the
  tokenizer's chat-template hash.
* `fingerprint()` hashes all of it, so a template edit invalidates old checkpoints loudly.
* `save()` / `load()` write `prompt_format.json` next to the adapter; the evaluation script reads
  it from the same directory and refuses to run on a mismatch.

This is the check that `tests/test_context.py` does for dialogue state, applied to the
training/evaluation boundary where the cost of a silent drift is much higher.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

__all__ = ["PromptFormat", "DEFAULT_SYSTEM", "PROMPT_FORMAT_FILE"]

DEFAULT_SYSTEM = (
    "You are a careful problem solver. Reason step by step, then give the final answer inside "
    "\\boxed{}."
)
PROMPT_FORMAT_FILE = "prompt_format.json"


@dataclass(frozen=True)
class PromptFormat:
    mode: str = "chat"                     # "chat" -> apply_chat_template, "raw" -> plain encode
    system: str | None = DEFAULT_SYSTEM
    template_name: str = "tokenizer-chat"
    chat_template_sha: str | None = None    # filled by `bind_tokenizer`
    eos_token: str | None = None            # recorded for diagnostics, not used for encoding
    extra: dict[str, Any] = field(default_factory=dict)

    # -- binding -----------------------------------------------------------------------
    def bind_tokenizer(self, tokenizer: Any) -> "PromptFormat":
        """Record the tokenizer's chat template hash so a template change is detectable."""
        template = getattr(tokenizer, "chat_template", None)
        sha = None
        if template:
            blob = template if isinstance(template, str) else json.dumps(template, sort_keys=True)
            sha = hashlib.sha256(blob.encode()).hexdigest()[:12]
        return PromptFormat(
            mode=self.mode,
            system=self.system,
            template_name=self.template_name,
            chat_template_sha=sha,
            eos_token=self.eos_token,
            extra=dict(self.extra),
        )

    def with_tokenizer_probe(self, tokenizer: Any, text: str = "Step 1: 19 - 9 = 10") -> "PromptFormat":
        """Record how this tokenizer encodes a fixed string.

        Why: `AutoTokenizer.from_pretrained(dir)` picks its wrapper class from the model config as
        well as the tokenizer files, so the *same* `tokenizer.json` can tokenize differently in two
        directories (a qwen2 config selects `Qwen2Tokenizer` with its own splitting regex; without
        it the generic backend is used). That changes every training id. Recording the ids at
        training time and re-checking them at load time is the only reliable guard.
        """
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        extra = dict(self.extra) | {"tokenizer_probe": {"text": text, "ids": [int(i) for i in ids]}}
        return PromptFormat(self.mode, self.system, self.template_name, self.chat_template_sha,
                            self.eos_token, extra)

    def check_tokenizer(self, tokenizer: Any) -> None:
        """Raise if this tokenizer does not reproduce the ids recorded at training time."""
        probe = self.extra.get("tokenizer_probe")
        if not probe:
            return
        got = [int(i) for i in tokenizer(probe["text"], add_special_tokens=False)["input_ids"]]
        want = [int(i) for i in probe["ids"]]
        if got != want:
            raise ValueError(
                "tokenizer mismatch: this tokenizer encodes "
                f"{probe['text']!r} as {got}, but training recorded {want}. The wrapper class "
                f"({type(tokenizer).__name__}) or the tokenizer files differ from training; the "
                "model would be evaluated on tokens it never saw."
            )

    # -- encoding ----------------------------------------------------------------------
    def encode(self, tokenizer: Any, question: str, system: str | None = None) -> list[int]:
        """Token ids for the prompt, ending where the model should start the completion."""
        if self.mode == "raw":
            return list(tokenizer.encode(question, add_special_tokens=True))
        if self.mode != "chat":
            raise ValueError(f"unknown prompt mode {self.mode!r} (expected 'chat' or 'raw')")

        sys_text = system if system is not None else self.system
        messages = ([{"role": "system", "content": sys_text}] if sys_text else []) + [
            {"role": "user", "content": question.strip()}
        ]
        # Ask for a plain list first: transformers ≥ 5 returns a BatchEncoding under
        # `return_tensors=None`, and BatchEncoding subclasses UserDict, not dict, so a naive
        # `list(ids)` silently yields the *keys* ("input_ids", "attention_mask") — two tokens.
        try:
            ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=False
            )
        except TypeError:  # older signature
            ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors=None
            )
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return [int(i) for i in ids]

    # -- identity ----------------------------------------------------------------------
    def fingerprint(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def describe(self) -> str:
        system = (self.system[:40] + "…") if self.system and len(self.system) > 40 else (self.system or "none")
        return (f"prompt={self.mode} system={system!r} "
                f"chat_template={self.chat_template_sha or 'n/a'} fp={self.fingerprint()}")

    # -- persistence -------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"fingerprint": self.fingerprint()}

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / PROMPT_FORMAT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path, strict: bool = True) -> "PromptFormat | None":
        """Load the recorded format. `strict` raises if the recorded fingerprint no longer matches."""
        path = Path(directory) / PROMPT_FORMAT_FILE
        if not path.exists():
            if strict:
                raise FileNotFoundError(
                    f"{path} not found. A checkpoint trained through training/train_hf_qlora.py "
                    "writes this file; without it the evaluation prompt format is a guess."
                )
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        recorded = data.pop("fingerprint", None)
        fmt = cls(**data)
        if strict and recorded and recorded != fmt.fingerprint():
            raise ValueError(
                f"prompt format fingerprint mismatch: recorded {recorded}, recomputed "
                f"{fmt.fingerprint()}. The file was edited after training."
            )
        return fmt

    def assert_compatible(self, other: "PromptFormat") -> None:
        if self.fingerprint() != other.fingerprint():
            raise ValueError(
                "prompt format mismatch between checkpoint and current run: "
                f"{self.describe()} vs {other.describe()}"
            )


def describe_batch(tokenizer: Any, fmt: PromptFormat, questions: Sequence[str],
                   max_new_tokens: int = 0) -> list[dict[str, Any]]:
    """Length audit used by the pre-training data check."""
    out = []
    for q in questions:
        ids = fmt.encode(tokenizer, q)
        out.append({"question": q, "prompt_tokens": len(ids), "prompt_ids": ids[:8],
                    "truncated": bool(max_new_tokens and len(ids) > max_new_tokens)})
    return out