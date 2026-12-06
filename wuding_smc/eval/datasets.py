"""Datasets (SPEC §5.5) and their honest subsetting rules.

Bundled fixtures always come with their provenance stamped on them, because an undeclared
subset invalidates cross-paper comparison. Loaders for the real splits prefer a local path and
fall back to `datasets` when it is installed; nothing is silently sampled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ..data.synthetic_cot import make_jsonl_rows, make_examples

__all__ = [
    "load_jsonl",
    "load_gsm8k",
    "load_math500",
    "load_humaneval",
    "mmlu_stem_subjects",
    "make_fixture_split",
    "DATASET_TABLE",
]

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent

DATASET_TABLE = {
    "gsm8k": {"split": "test", "size": 1319},
    "math500": {"split": "test", "size": 500},
    "humaneval": {"split": "test", "size": 164},
    "mmlu_stem": {"split": "test", "size": None, "note": "18-subject STEM split, pinned in configs/mmlu_stem.yaml"},
    "synthetic_cot": {"split": "fixture", "size": None, "note": "harness self-test only; never a benchmark claim"},
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"dataset file not found: {p}")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_hf(name: str, config: str | None = None, split: str = "test",
             limit: int | None = None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            f"`datasets` is required to fetch {name}; install it or pass a local jsonl path"
        ) from exc
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    rows: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        rows.append(dict(row))
    return rows


def load_gsm8k(local_path: str | Path | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    """GSM8K test split (1,319). `limit` must be reported next to any result that uses it."""
    if local_path is not None:
        rows = load_jsonl(local_path)
        return rows[:limit] if limit else rows
    rows = _load_hf("gsm8k", "main", "test")
    return rows[:limit] if limit else rows


def load_math500(local_path: str | Path | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    if local_path is not None:
        rows = load_jsonl(local_path)
        return rows[:limit] if limit else rows
    rows = _load_hf("HuggingFaceH4/MATH-500", None, "test")
    return rows[:limit] if limit else rows


def load_humaneval(local_path: str | Path | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    if local_path is not None:
        rows = load_jsonl(local_path)
        return rows[:limit] if limit else rows
    rows = _load_hf("openai/openai_humaneval", "openai_humaneval", "test")
    return rows[:limit] if limit else rows


def mmlu_stem_subjects(config_dir: str | Path | None = None) -> list[str]:
    import yaml

    root = Path(config_dir) if config_dir else PACKAGE_ROOT / "configs"
    data = yaml.safe_load((root / "mmlu_stem.yaml").read_text(encoding="utf-8"))
    return list(data["subjects"])


def make_fixture_split(n_eval: int = 24, n_train: int = 512,
                       seed: int = 1234, ops: tuple[str, ...] = ("+", "-", "*")) -> dict[str, list[dict]]:
    """Bundled harness fixture. Provenance is stamped so it can never pass as a benchmark."""
    eval_rows = make_jsonl_rows(make_examples(n_eval, seed=seed, ops=ops))
    train_rows = make_jsonl_rows(make_examples(n_train, seed=seed + 1, ops=ops))
    for rows, split in ((eval_rows, "eval"), (train_rows, "train")):
        for row in rows:
            row["source"] = "synthetic_cot"
            row["split"] = split
    return {"eval": eval_rows, "train": train_rows}