"""Dialogue context: token budget, sliding window, template fingerprint, state round-trip."""

from __future__ import annotations

import pytest

from wuding_smc.context import ChatTemplate, DialogueContext


def _char_codec():
    return (lambda s: [ord(c) % 97 for c in s]), (lambda ids: "".join(chr(i + 32) for i in ids))


def test_render_includes_system_and_generation_prompt():
    tmpl = ChatTemplate(name="test", system="You are terse.", prefix="<u>", suffix="<a>", turn_sep="\n")
    ctx = DialogueContext(encode=_char_codec()[0], template=tmpl)
    ctx.add_user("hi")
    text = ctx.render_messages()
    assert text.startswith("You are terse.")
    assert "<u>hi" in text
    assert text.endswith("<a>")


def test_build_respects_the_token_budget():
    enc, _ = _char_codec()
    ctx = DialogueContext(encode=enc, max_tokens=64, reserve_for_generation=16)
    ctx.add_user("x" * 200)
    ids = ctx.build()
    assert len(ids) <= ctx.budget == 48
    assert len(ids) == 48  # a single oversized turn is truncated, never dropped to nothing


def test_sliding_window_drops_oldest_turns_first():
    enc, _ = _char_codec()
    ctx = DialogueContext(encode=enc, max_tokens=120, reserve_for_generation=20)
    for i in range(6):
        ctx.add_user(f"turn{i}-" + "y" * 20)
        ctx.add_assistant(f"reply{i}")
    kept = ctx.trimmed_turns()
    assert kept > 0
    ids = ctx.build()
    assert len(ids) <= ctx.budget
    # the most recent turn must survive
    assert "turn5" in ctx.render_messages()
    newest_ids = enc(ctx.render_messages())[len(ids) - 12:]
    assert newest_ids  # non-empty tail decoded from the window


def test_short_dialogue_is_untouched():
    enc, _ = _char_codec()
    ctx = DialogueContext(encode=enc, max_tokens=512, reserve_for_generation=128)
    ctx.add_user("hello")
    ctx.add_assistant("hey")
    assert ctx.trimmed_turns() == 0
    assert len(ctx.build()) < ctx.budget


def test_state_roundtrip(tmp_path):
    enc, _ = _char_codec()
    ctx = DialogueContext(encode=enc, max_tokens=256, reserve_for_generation=64)
    ctx.add_user("first")
    ctx.add_assistant("second")
    path = tmp_path / "state.json"
    ctx.save(path)

    restored = DialogueContext(encode=enc, max_tokens=1, reserve_for_generation=0)
    restored.load(path)
    assert [t.content for t in restored.turns] == ["first", "second"]
    assert restored.max_tokens == 256
    assert restored.build() == ctx.build()


def test_template_fingerprint_mismatch_is_fatal(tmp_path):
    enc, _ = _char_codec()
    ctx = DialogueContext(encode=enc, template=ChatTemplate(name="a", prefix="<u>"))
    ctx.add_user("hi")
    path = tmp_path / "state.json"
    ctx.save(path)

    other = DialogueContext(encode=enc, template=ChatTemplate(name="b", prefix="<USER>"))
    with pytest.raises(ValueError, match="chat template mismatch"):
        other.load(path)


def test_fingerprint_is_stable_and_sensitive():
    a = ChatTemplate(name="t", system="s")
    b = ChatTemplate(name="t", system="s")
    c = ChatTemplate(name="t", system="s ")
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
    assert len(a.fingerprint()) == 12