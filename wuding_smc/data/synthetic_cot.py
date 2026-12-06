"""Deterministic synthetic chain-of-thought arithmetic corpus.

The reference backbone is trained on this so the whole pipeline (prompt -> stepwise reasoning
-> \\boxed{} answer -> rule verifier -> answer extraction -> accuracy) is exercised with
something that actually has a right answer. It is a harness fixture, not a benchmark: no
number computed on it may be reported as a GSM8K/MATH result.
"""

from __future__ import annotations

import random
from typing import Iterable, Sequence

__all__ = ["make_examples", "prompt_of", "completion_of", "make_jsonl_rows"]

_OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
}


def _example(rng: random.Random, idx: int, ops: Sequence[str]) -> dict:
    op = rng.choice(list(ops))
    a = rng.randint(2, 19)
    b = rng.randint(2, 9)
    if op == "-":
        a, b = max(a, b), min(a, b)
        if a == b:
            a += 3
    value = _OPS[op](a, b)
    question = f"Q: What is {a} {op} {b}?\nA: "
    completion = (
        f"Step 1: {a} {op} {b} = {value}\n"
        f"Step 2: the answer is {value}\n"
        f"\\boxed{{{value}}}"
    )
    return {
        "id": f"syn-{idx:05d}",
        "prompt": question,
        "completion": completion,
        "answer": str(value),
        "op": op,
    }


def make_examples(n: int, seed: int = 0, ops: Sequence[str] = ("+", "-", "*")) -> list[dict]:
    rng = random.Random(seed)
    return [_example(rng, i, ops) for i in range(n)]


def prompt_of(example: dict) -> str:
    return example["prompt"]


def completion_of(example: dict) -> str:
    return example["completion"]


def make_jsonl_rows(examples: Iterable[dict]) -> list[dict]:
    return [
        {"id": e["id"], "question": e["prompt"].rstrip(), "answer": e["answer"],
         "cot": e["completion"]}
        for e in examples
    ]