"""The entry points are part of the interface, so they get tests like everything else.

These exist because the two entry points spent a release as shell scripts only: on AI Studio the
hub refuses `.sh`, and a pipeline nobody can invoke is a pipeline that does not exist. Now the
logic lives in `train.py` / `run.py`, and the shell files are wrappers that must stay trivial.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


def test_train_help_exits_zero():
    out = run("train.py", "--help")
    assert out.returncode == 0
    assert "preflight -> train -> evaluate -> export" in out.stdout


def test_train_without_preset_prints_usage():
    # argv[1] starting with '-' is the "no preset given" path; it must fail loudly, not traceback.
    out = run("train.py", "-x")
    assert out.returncode == 2
    assert "usage" in out.stderr.lower()


def test_train_unknown_preset_is_rejected():
    out = run("train.py", "enormous", "--steps", "1")
    assert out.returncode == 2
    assert "no preset enormous" in out.stderr


def test_train_lists_every_preset():
    out = run("train.py", "--list")
    assert out.returncode == 0
    presets = sorted(p.stem for p in (ROOT / "configs" / "presets").glob("*.yaml"))
    for name in presets:
        assert name in out.stdout
    # The four pipeline presets plus the from-scratch sizes; adding a preset must not need a test edit.
    assert {"cpu", "large", "medium", "small"} <= set(presets)
    assert any(p.startswith("fromscratch-") for p in presets)


def test_run_help_exits_zero():
    out = run("run.py", "--help")
    assert out.returncode == 0
    assert "--no-install" in out.stdout


def test_run_no_install_fails_loudly_when_a_dependency_is_missing():
    # A stale copy without deps must exit non-zero and name the missing package, not proceed.
    out = run("run.py", "--quick", "--no-install")
    if "FAILED" not in out.stdout:
        pytest.skip("this environment already has every dependency")
    assert out.returncode == 1


def test_shell_wrappers_contain_no_pipeline_logic():
    for name, target in (("train.sh", "train.py"), ("run.sh", "run.py")):
        text = (ROOT / name).read_text()
        assert f"python3 {target}" in text
        # A wrapper is allowed a shebang, a comment, `set`, `cd` and one exec. Nothing else.
        body = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        assert len(body) <= 3, f"{name} grew logic; move it into {target}"


def test_package_skips_caches_and_step_dirs():
    import package

    assert package.wanted(Path("wuding_smc/decoder.py"), mini=False)
    assert not package.wanted(Path("wuding_smc/__pycache__/decoder.cpython-312.pyc"), mini=False)
    assert not package.wanted(Path("checkpoints/tiny_hf_cpu/model.safetensors"), mini=False)
    assert not package.wanted(Path("logs/train.log"), mini=False)
    assert package.wanted(Path("data/cot_train.jsonl"), mini=False)
    assert not package.wanted(Path("data/cot_train.jsonl"), mini=True)
    assert package.wanted(Path("train.py"), mini=True)


def test_package_manifest_is_deterministic(tmp_path):
    import package

    target = tmp_path / "x"
    target.mkdir()
    (target / "a.txt").write_text("a")
    (target / "b.txt").write_text("b")
    package.manifest(target)
    first = (target / "MANIFEST.sha256").read_text()
    package.manifest(target)
    assert (target / "MANIFEST.sha256").read_text() == first
    assert "a.txt" in first and "MANIFEST.sha256" not in first
