"""`.wsmc` bundle: contract, hash verification, and refusal to load a damaged model."""

from __future__ import annotations

import json
import zipfile

import pytest
import torch

pytest.importorskip("safetensors", reason="bundle tests write real safetensors files")

from wuding_smc.bundle import (
    BundleError,
    describe,
    extract_bundle,
    save_bundle,
    verify_bundle,
)


@pytest.fixture()
def model_dir(tmp_path):
    from safetensors.torch import save_file

    d = tmp_path / "ckpt"
    d.mkdir()
    save_file({"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 3}), encoding="utf-8")
    (d / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0}, "merges": []}}), encoding="utf-8")
    (d / "prompt_format.json").write_text(json.dumps(
        {"mode": "chat", "system": "s", "chat_template_sha": "abc", "eos_token": "<e>", "fingerprint": "fp123"}
    ), encoding="utf-8")
    return d


def test_round_trip_preserves_weights_and_prompt_fingerprint(model_dir, tmp_path):
    from safetensors.torch import load_file

    path = save_bundle(model_dir, tmp_path / "m.wsmc")
    manifest = verify_bundle(path)
    assert manifest.prompt_fingerprint == "fp123"
    assert set(manifest.members) == {"model.safetensors", "config.json", "tokenizer.json", "prompt_format.json"}

    out = extract_bundle(path, tmp_path / "out")
    a = load_file(str(model_dir / "model.safetensors"))
    b = load_file(str(out / "model.safetensors"))
    assert a.keys() == b.keys()
    assert torch.equal(a["w"], b["w"])
    assert json.loads((out / "prompt_format.json").read_text())["fingerprint"] == "fp123"
    assert "prompt fp123" in describe(path)


def test_corrupted_member_is_rejected(model_dir, tmp_path):
    path = save_bundle(model_dir, tmp_path / "m.wsmc")

    # Rewrite the archive with one member's bytes altered but the manifest untouched: the hash
    # check is the only thing that can catch this, which is exactly why it is asserted here.
    with zipfile.ZipFile(path) as zf:
        members = {n: zf.read(n) for n in zf.namelist()}
    members["config.json"] = members["config.json"] + b" "
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)

    with pytest.raises(BundleError, match="hash mismatch"):
        verify_bundle(path)


def test_missing_prompt_contract_is_refused_at_export(model_dir, tmp_path):
    (model_dir / "prompt_format.json").unlink()
    with pytest.raises(BundleError, match="prompt format"):
        save_bundle(model_dir, tmp_path / "m.wsmc")


def test_member_not_listed_in_manifest_is_rejected(model_dir, tmp_path):
    path = save_bundle(model_dir, tmp_path / "m.wsmc")
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr("extra_notes.txt", "smuggled")
    with pytest.raises(BundleError, match="absent from the manifest"):
        verify_bundle(path)
    # lenient mode keeps working for older bundles that predate a member type
    assert verify_bundle(path, strict_members=False).version >= 1