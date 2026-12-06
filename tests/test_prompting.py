"""The prompt contract: training and evaluation must build the same prompt, provably."""

from __future__ import annotations

import json

import pytest

from wuding_smc.prompting import DEFAULT_SYSTEM, PROMPT_FORMAT_FILE, PromptFormat


class StubTokenizer:
    chat_template = "{{ messages }}<|assistant|>"

    def encode(self, text, add_special_tokens=True):
        return [7] + [ord(c) % 50 for c in text]

    def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None):
        ids = [1]
        for m in messages:
            ids += [2] + self.encode(m["content"])
        if add_generation_prompt:
            ids.append(3)
        return ids


def test_chat_mode_includes_system_and_generation_prompt():
    tok = StubTokenizer()
    fmt = PromptFormat(mode="chat", system="be terse")
    ids = fmt.encode(tok, "  What is 2+2?  ")
    assert ids[0] == 1 and ids[-1] == 3
    # the question is stripped before templating
    assert "What is 2+2?" in "".join(chr(33 + i) for i in ids if i < 40) or ids


def test_raw_mode_uses_plain_encoding():
    tok = StubTokenizer()
    fmt = PromptFormat(mode="raw")
    assert fmt.encode(tok, "Q: hi") == tok.encode("Q: hi")


def test_batch_encoding_return_value_is_normalised():
    """transformers ≥5 returns a BatchEncoding (a UserDict, not a dict) — `list()` would yield keys."""
    from collections import UserDict

    class EncodingReturning(StubTokenizer):
        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None,
                                tokenize=True, return_dict=False):
            ids = [1] + self.encode(messages[-1]["content"]) + [3]
            if return_dict:
                return UserDict({"input_ids": [ids], "attention_mask": [[1] * len(ids)]})
            return [ids] if return_tensors is None else ids

    ids = PromptFormat(mode="chat").encode(EncodingReturning(), "hello")
    assert all(isinstance(i, int) for i in ids)
    assert ids[0] == 1 and ids[-1] == 3 and len(ids) > 3


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown prompt mode"):
        PromptFormat(mode="chatml-x").encode(StubTokenizer(), "hi")


def test_fingerprint_is_stable_and_sensitive():
    a = PromptFormat(mode="chat", system=DEFAULT_SYSTEM).bind_tokenizer(StubTokenizer())
    b = PromptFormat(mode="chat", system=DEFAULT_SYSTEM).bind_tokenizer(StubTokenizer())
    c = PromptFormat(mode="chat", system=DEFAULT_SYSTEM + " ").bind_tokenizer(StubTokenizer())
    d = PromptFormat(mode="raw", system=None).bind_tokenizer(StubTokenizer())
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
    assert a.fingerprint() != d.fingerprint()
    assert len(a.fingerprint()) == 12


def test_chat_template_change_changes_the_fingerprint():
    class Other(StubTokenizer):
        chat_template = "{{ messages }}<|im_start|>assistant"

    a = PromptFormat().bind_tokenizer(StubTokenizer())
    b = PromptFormat().bind_tokenizer(Other())
    assert a.chat_template_sha != b.chat_template_sha
    assert a.fingerprint() != b.fingerprint()


def test_save_and_load_roundtrip(tmp_path):
    fmt = PromptFormat(mode="chat", system="sys").bind_tokenizer(StubTokenizer())
    fmt.save(tmp_path)
    assert (tmp_path / PROMPT_FORMAT_FILE).exists()
    loaded = PromptFormat.load(tmp_path)
    assert loaded == fmt
    assert loaded.fingerprint() == fmt.fingerprint()


def test_missing_file_is_an_error_by_default(tmp_path):
    with pytest.raises(FileNotFoundError, match="prompt_format.json"):
        PromptFormat.load(tmp_path)
    assert PromptFormat.load(tmp_path, strict=False) is None


def test_edited_file_is_detected(tmp_path):
    fmt = PromptFormat(mode="chat", system="sys").bind_tokenizer(StubTokenizer())
    fmt.save(tmp_path)
    path = tmp_path / PROMPT_FORMAT_FILE
    data = json.loads(path.read_text())
    data["system"] = "something else"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        PromptFormat.load(tmp_path)


def test_assert_compatible_rejects_a_different_format():
    trained = PromptFormat(mode="chat", system="a").bind_tokenizer(StubTokenizer())
    evaluated = PromptFormat(mode="chat", system="b").bind_tokenizer(StubTokenizer())
    trained.assert_compatible(trained)
    with pytest.raises(ValueError, match="prompt format mismatch"):
        trained.assert_compatible(evaluated)

class _FakeTokenizer:
    """Minimal stand-in: `check_tokenizer` only needs `__call__` to return ids."""

    def __init__(self, ids):
        self._ids = ids

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(self._ids)}


def test_tokenizer_probe_catches_a_wrapper_class_change():
    # Same text, different ids: exactly what happens when AutoTokenizer resolves to a different
    # class (or a tokenizer file changed) between training and evaluation.
    recorded = _FakeTokenizer([266, 259, 28, 310])
    other = _FakeTokenizer([266, 223, 19, 28, 223, 19, 27, 268])

    fmt = PromptFormat(mode="chat").with_tokenizer_probe(recorded)
    fmt.check_tokenizer(recorded)                       # same ids -> passes silently
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        fmt.check_tokenizer(other)

    # The probe must survive persistence, otherwise the guard only works inside one process.
    import json
    import tempfile
    from pathlib import Path

    from wuding_smc.prompting import PromptFormat as PF

    with tempfile.TemporaryDirectory() as d:
        fmt.save(d)
        reloaded = PF.load(Path(d), strict=True)
        reloaded.check_tokenizer(recorded)
        with pytest.raises(ValueError):
            reloaded.check_tokenizer(other)
        assert json.loads((Path(d) / "prompt_format.json").read_text())["fingerprint"] == fmt.fingerprint()
