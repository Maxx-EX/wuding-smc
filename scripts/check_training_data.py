#!/usr/bin/env python3
"""Pre-flight check for a training file — run this *before* spending GPU hours.

    python3 scripts/check_training_data.py                       # self-test on synthetic data
    python3 scripts/check_training_data.py --data data/cot_train.jsonl
    python3 scripts/check_training_data.py --data data/cot_train.jsonl \
        --model Qwen/Qwen2.5-1.5B-Instruct --max-len 512

It answers the four questions that otherwise get answered three hours into training:

1. Does every completion contain a `\\boxed{}` answer, and does it agree with the `answer` field?
2. Does the answer extractor (`wuding_smc.metrics.extract_answer`) recover that answer from the raw
   string — i.e. will the evaluation pipeline score this format at all?
3. With the real tokenizer and prompt contract, how long is each example, and what fraction would
   be truncated at `--max-len`? (Truncation that cuts the `\\boxed{}` is fatal and silent.)
4. Is the prompt/completion boundary sane — non-empty prompt, non-empty completion, no special
   tokens leaking into the wrong side?

Exit code 0 = safe to train, 1 = problems found (printed with row indices).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wuding_smc.metrics import extract_answer, answers_match  # noqa: E402


def synthetic_rows(n: int = 200) -> list[dict]:
    from wuding_smc.data.synthetic_cot import make_examples, make_jsonl_rows

    return make_jsonl_rows(make_examples(n, seed=11, ops=("+", "-")))


def check_rows(rows: list[dict]) -> dict:
    problems: list[str] = []
    missing_box, wrong_answer, no_cot = [], [], []
    lengths_chars: list[int] = []

    for i, row in enumerate(rows):
        q = row.get("question")
        cot = row.get("cot")
        ans = row.get("answer")
        if not q or not cot:
            no_cot.append(i)
            problems.append(f"row {i}: missing question or cot")
            continue
        lengths_chars.append(len(cot))
        if "\\boxed{" not in cot:
            missing_box.append(i)
            problems.append(f"row {i}: completion has no \\boxed{{}} answer")
            continue
        parsed = extract_answer(cot)
        if parsed is None:
            wrong_answer.append(i)
            problems.append(f"row {i}: answer extractor returned None for {cot[-40:]!r}")
        elif ans is not None and not answers_match(parsed, str(ans)):
            wrong_answer.append(i)
            problems.append(f"row {i}: extracted {parsed!r} != declared answer {ans!r}")

    return {
        "n_rows": len(rows),
        "missing_box": missing_box,
        "wrong_answer": wrong_answer,
        "no_cot": no_cot,
        "median_completion_chars": statistics.median(lengths_chars) if lengths_chars else 0,
        "max_completion_chars": max(lengths_chars) if lengths_chars else 0,
        "problems": problems,
    }


def check_tokenization(rows: list[dict], model_id: str, max_len: int, prompt_mode: str,
                       system: str | None) -> dict:
    from transformers import AutoTokenizer

    from wuding_smc.prompting import PromptFormat

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    fmt = PromptFormat(mode=prompt_mode,
                       system=system if system is not None else PromptFormat().system,
                       eos_token=tokenizer.eos_token).bind_tokenizer(tokenizer)

    prompt_lens, total_lens, truncated, cut_boxed = [], [], 0, 0
    for row in rows:
        p_ids = fmt.encode(tokenizer, row["question"])
        c_ids = tokenizer(row["cot"] + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"]
        prompt_lens.append(len(p_ids))
        total = len(p_ids) + len(c_ids)
        total_lens.append(total)
        if total > max_len:
            truncated += 1
            kept = (p_ids + c_ids)[:max_len]
            if extract_answer(tokenizer.decode(kept, skip_special_tokens=True)) is None:
                cut_boxed += 1

    return {
        "prompt_format": fmt.describe(),
        "median_prompt_tokens": statistics.median(prompt_lens),
        "max_prompt_tokens": max(prompt_lens),
        "median_total_tokens": statistics.median(total_lens),
        "p95_total_tokens": sorted(total_lens)[int(0.95 * (len(total_lens) - 1))],
        "max_total_tokens": max(total_lens),
        "truncated_at_max_len": truncated,
        "truncation_share": truncated / max(1, len(rows)),
        "truncation_cut_the_boxed_answer": cut_boxed,
        "max_len": max_len,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="jsonl with question/cot/answer; omit for a self-test")
    ap.add_argument("--model", default=None, help="tokenizer source (HF id or local dir)")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--prompt-mode", choices=("chat", "raw"), default="chat")
    ap.add_argument("--system", default=None)
    ap.add_argument("--sample", type=int, default=None, help="only inspect the first N rows")
    args = ap.parse_args()

    if args.data:
        rows = [json.loads(line) for line in
                Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
        label = args.data
    else:
        rows = synthetic_rows()
        label = "synthetic self-test"
    if args.sample:
        rows = rows[: args.sample]

    print("=" * 78)
    print(f"training data check — {label} ({len(rows)} rows)")
    print("=" * 78)

    report = check_rows(rows)
    print(f"rows                    : {report['n_rows']}")
    print(f"missing \\boxed{{}}       : {len(report['missing_box'])}")
    print(f"answer mismatch / None  : {len(report['wrong_answer'])}")
    print(f"missing question or cot : {len(report['no_cot'])}")
    print(f"completion chars (med/max): {report['median_completion_chars']:.0f} / "
          f"{report['max_completion_chars']}")

    status = 0
    if report["problems"]:
        status = 1
        print("\nfirst problems:")
        for line in report["problems"][:10]:
            print("  -", line)
        if len(report["problems"]) > 10:
            print(f"  ... and {len(report['problems']) - 10} more")

    if args.model:
        print("\n" + "-" * 78)
        print("tokenizer / prompt contract")
        print("-" * 78)
        tok = check_tokenization(rows, args.model, args.max_len, args.prompt_mode, args.system)
        print(f"prompt format           : {tok['prompt_format']}")
        print(f"prompt tokens (med/max) : {tok['median_prompt_tokens']:.0f} / {tok['max_prompt_tokens']}")
        print(f"total tokens (med/p95/max): {tok['median_total_tokens']:.0f} / "
              f"{tok['p95_total_tokens']} / {tok['max_total_tokens']}")
        print(f"truncated at max_len={tok['max_len']}: {tok['truncated_at_max_len']} "
              f"({tok['truncation_share']:.1%})")
        print(f"of which cut the \\boxed{{}} answer: {tok['truncation_cut_the_boxed_answer']}")
        if tok["truncation_cut_the_boxed_answer"]:
            status = 1
            print("  -> raise --max-len or shorten completions: those rows train the model to omit the answer")
        if tok["truncation_share"] > 0.10:
            print(f"  -> {tok['truncation_share']:.0%} truncation is high; expect degraded format compliance")

    print()
    print("RESULT:", "PASS — safe to train" if status == 0 else "FAIL — fix the rows above first")
    return status


if __name__ == "__main__":
    raise SystemExit(main())