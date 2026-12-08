#!/usr/bin/env python3
"""Build the release archive: a stage copy, a sha256 manifest, and a zip beside the project.

    python3 scripts/package.py                 # full archive (tests, fixtures, docs)
    python3 scripts/package.py --mini          # ~140 KB code-only archive for phone uploads
    python3 scripts/package.py --out /tmp/pkgs # put the zip somewhere else

Pure Python so the same command works where `.sh` is banned (AI Studio's hub) and where it is not.
Verification is honest about what each archive contains: the full build runs the test suite and
smoke demo inside the extracted copy, the mini build only parses every `.py`, because it ships
without the fixtures and tests those checks need.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "dist", "build", "logs", ".venv"}
SKIP_SUFFIX = {".pyc", ".log", ".zip", ".wsmc", ".gguf"}
SKIP_REL = {"checkpoints/tiny_hf_cpu"}
MINI_SKIP = {"checkpoints", "data", "results", "docs", "tests", "SPEC.md", "logs"}


def version() -> str:
    for line in (ROOT / "pyproject.toml").read_text().splitlines():
        if line.startswith("version"):
            return line.split("=")[1].strip().strip('"').strip("'")
    return "0.0.0"


def wanted(rel: Path, mini: bool) -> bool:
    parts = rel.parts
    if any(p in SKIP_DIRS for p in parts):
        return False
    if any(p.startswith("step") and p[4:].isdigit() for p in parts):
        return False
    if rel.suffix in SKIP_SUFFIX or rel.name.endswith(".egg-info"):
        return False
    if rel.as_posix() in SKIP_REL or rel.as_posix().startswith("checkpoints/tiny_hf_cpu"):
        return False
    if mini and parts[0] in MINI_SKIP:
        return False
    return True


def stage(dest: Path, mini: bool, name: str) -> int:
    count = 0
    for src in sorted(ROOT.rglob("*")):
        rel = src.relative_to(ROOT)
        if src.is_dir() or not wanted(rel, mini):
            continue
        out = dest / name / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        count += 1
    return count


def manifest(target: Path) -> None:
    lines = []
    for path in sorted(target.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(target).as_posix()}")
    (target / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def verify(zip_path: Path, name: str, mini: bool) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        unpacked = Path(tmp) / name
        if not unpacked.exists():
            print("   unpacked directory missing", file=sys.stderr)
            return False
        if mini:
            for py in unpacked.rglob("*.py"):
                compile(py.read_text(), str(py), "exec")
            print("   every .py compiles in the extracted copy")
            return True
        code = subprocess.call([sys.executable, "-m", "pytest", "tests", "-q"],
                               cwd=unpacked, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if code != 0:
            print("   tests failed in the clean copy", file=sys.stderr)
            return False
        code = subprocess.call([sys.executable, "scripts/smoke_demo.py"], cwd=unpacked,
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print(f"   tests green + smoke_demo ok in the clean copy" if code == 0
              else "   smoke_demo failed in the clean copy")
        return code == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--out", default=str(ROOT.parent))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    ver = version()
    name = f"wuding-smc-v{ver}" + ("-mini" if args.mini else "")
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{name}.zip"

    print("== 1/4 stage ==")
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        count = stage(staged, args.mini, name)
        print(f"   {count} files")

        print("== 2/4 manifest ==")
        manifest(staged / name)

        print("== 3/4 archive ==")
        if zip_path.exists():
            zip_path.unlink()
        total = 0
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for path in sorted((staged / name).rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(staged).as_posix())
                    total += path.stat().st_size
        size_mb = zip_path.stat().st_size / 2**20
        print(f"   {zip_path}  ({size_mb:.1f} MB raw {total / 2**20:.1f} MB, {count} files)")

    print("== 4/4 verify ==")
    ok = True if args.no_verify else verify(zip_path, name, args.mini)
    print("\n== done ==\n")
    print(f"   {zip_path}  ({zip_path.stat().st_size / 1024:.0f}K, {count} files, v{ver})")
    print(f"   verify with: unzip -q {zip_path.name} && cd {name} && sha256sum -c MANIFEST.sha256 | tail -3")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
