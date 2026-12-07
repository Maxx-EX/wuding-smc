#!/usr/bin/env python3
"""Download a base model to a local directory, preferring the fastest mirror available.

    python3 scripts/fetch_model.py Qwen/Qwen2.5-7B-Instruct --out models/qwen7b
    python3 scripts/fetch_model.py Qwen/Qwen2.5-1.5B-Instruct --source hf

Why this exists: on a China-hosted GPU box, `from_pretrained("Qwen/...")` spends the first ten
minutes of a paid session pulling weights from huggingface.co, often at a few hundred KB/s, and
times out mid-file. ModelScope and the hf-mirror endpoint both serve the same bytes locally.

Order of attempts: modelscope (if the package is installed) -> HF_ENDPOINT mirror -> plain HF.
Each attempt is verified by loading the config and tokenizer from the result, not by trusting
the downloader's exit code.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def verify(path: Path) -> bool:
    """A directory is usable only if the tokenizer and config actually load from it."""
    try:
        from transformers import AutoConfig, AutoTokenizer

        AutoConfig.from_pretrained(str(path))
        AutoTokenizer.from_pretrained(str(path))
        return True
    except Exception as exc:
        print(f"    verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False


def try_modelscope(model_id: str, out: Path) -> bool:
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except Exception:
        print("  modelscope not installed (pip install modelscope)", file=sys.stderr)
        return False
    print(f"  modelscope -> {out}")
    try:
        snapshot_download(model_id, local_dir=str(out))
    except Exception as exc:
        print(f"  modelscope failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False
    return verify(out)


def try_hf(model_id: str, out: Path) -> bool:
    endpoint = os.environ.get("HF_ENDPOINT", "")
    print(f"  huggingface -> {out}" + (f"  (endpoint {endpoint})" if endpoint else ""))
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"  huggingface_hub unavailable: {exc}", file=sys.stderr)
        return False
    try:
        snapshot_download(model_id, local_dir=str(out), max_workers=4,
                          ignore_patterns=["*.pth", "*.bin", "original/*"])
    except Exception as exc:
        print(f"  hf failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False
    return verify(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("--out", required=True, help="local directory to fill")
    ap.add_argument("--source", choices=("auto", "modelscope", "hf"), default="auto")
    ap.add_argument("--force", action="store_true", help="re-download even if the directory verifies")
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    if out.exists() and not args.force and verify(out):
        print(f"{out} already holds a loadable model — nothing to do")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    attempts = {"modelscope": [try_modelscope], "hf": [try_hf],
                "auto": [try_modelscope, try_hf]}[args.source]

    for fn in attempts:
        if fn(args.model_id, out):
            size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**30
            print(f"ok: {args.model_id} -> {out}  ({size:.1f} GB)")
            print(f'   use it with: --model {out}')
            return 0

    print("all sources failed. On a China-hosted box:\n"
          "  pip install modelscope  (ModelScope serves Qwen without a mirror)\n"
          "  export HF_ENDPOINT=https://hf-mirror.com   (then retry --source hf)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
