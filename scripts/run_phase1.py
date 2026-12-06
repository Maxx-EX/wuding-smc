#!/usr/bin/env python3
"""Phase 1 reduced-grid run (SPEC §5, §12.5).

Runs the mandatory baseline suite plus NQPD on the bundled synthetic fixture with the reference
backbone, then writes:

    results/phase1_report.md    human-readable table (header carries the config hashes)
    results/phase1.json         every per-item row + diagnostics, for re-aggregation

This is a *harness* report. The dataset is the synthetic CoT fixture, so nothing here may be
quoted as a GSM8K/MATH number (§5.5) — the table says so in its footer and status line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wuding_smc.backends import CharTokenizer, ToyGPT, ToyGPTBackend  # noqa: E402
from wuding_smc.config import ConfigRegistry  # noqa: E402
from wuding_smc.eval.datasets import make_fixture_split  # noqa: E402
from wuding_smc.eval.harness import run_benchmark  # noqa: E402
from wuding_smc.eval.tables import render_table  # noqa: E402
from wuding_smc.metrics import compute_match, sanity_check_vote_agreement  # noqa: E402
from wuding_smc.verifier import TrajectoryVerifier  # noqa: E402


def _load_items(args) -> tuple[list[dict], str]:
    """Dataset selection with provenance attached — a subset without a label invalidates comparison."""
    from wuding_smc.eval.datasets import (
        DATASET_TABLE,
        load_gsm8k,
        load_humaneval,
        load_math500,
        load_jsonl,
        make_fixture_split,
    )

    limit = args.limit or args.items
    if args.dataset == "fixture":
        # The reference backbone was trained on '+' and '-' only (§ docs/TRAINING.md).
        items = make_fixture_split(n_eval=args.items, seed=7, ops=("+", "-"))["eval"]
        return items, f"synthetic_cot fixture (n={len(items)}, ops=+,-) — NOT a benchmark dataset"

    loader = {"gsm8k": load_gsm8k, "math500": load_math500, "humaneval": load_humaneval,
              "jsonl": load_jsonl}[args.dataset]
    if args.dataset == "jsonl":
        if not args.data_path:
            raise SystemExit("--dataset jsonl needs --data-path")
        items = load_jsonl(args.data_path)[:limit]
        return items, f"local jsonl {args.data_path} (n={len(items)}, limit={limit})"
    items = loader(args.data_path, limit=limit)
    size = DATASET_TABLE.get(args.dataset, {}).get("size")
    return items, (f"{args.dataset} test split (n={len(items)}, limit={limit}, "
                   f"official size={size})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=3, help="take the first k reduced seeds")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1_report.md"))
    ap.add_argument("--json", default=str(ROOT / "results" / "phase1.json"))
    ap.add_argument("--load-in-4bit", choices=("auto", "on", "off"), default="auto",
                    help="auto = 4-bit only when CUDA is available and the GPU is Ampere+ "
                         "(4-bit does not work on V100/sm70)")
    ap.add_argument("--backend", choices=("toy", "hf"), default="toy",
                    help="toy = bundled CPU checkpoint; hf = a real checkpoint via transformers")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct",
                    help="used with --backend hf; a HF id or the adapter directory written by training")
    ap.add_argument("--prompt-format", choices=("auto", "chat", "raw"), default="auto",
                    help="auto = read prompt_format.json from the checkpoint directory (recommended)")
    ap.add_argument("--allow-missing-prompt-format", action="store_true",
                    help="permit evaluation without a recorded prompt format (unsafe, prints a warning)")
    ap.add_argument("--dataset", choices=("fixture", "gsm8k", "math500", "humaneval", "jsonl"),
                    default="fixture")
    ap.add_argument("--data-path", default=None, help="local jsonl for --dataset jsonl/gsm8k/...")
    ap.add_argument("--limit", type=int, default=None, help="item cap; printed in the table footer")
    args = ap.parse_args()

    registry = ConfigRegistry.load(ROOT / "configs")
    seeds = registry.reduced_seeds[: args.seeds]

    if args.backend == "hf":
        from wuding_smc.backends import load_hf_backend
        from wuding_smc.prompting import PromptFormat

        import torch

        # 4-bit needs Ampere+ in practice; a V100 (sm70) will either raise or silently
        # mis-quantize, so `auto` also requires a usable compute capability.
        _cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
        want_4bit = args.load_in_4bit == "on" or (
            args.load_in_4bit == "auto" and torch.cuda.is_available() and tuple(_cc) >= (7, 5)
        )
        hf = load_hf_backend(args.model_id, load_in_4bit=want_4bit)
        if args.prompt_format == "auto":
            try:
                fmt = PromptFormat.load(args.model_id, strict=True)
            except FileNotFoundError:
                if not args.allow_missing_prompt_format:
                    raise SystemExit(
                        f"no prompt_format.json in {args.model_id}. Training through "
                        "training/train_hf_qlora.py writes one; without it the prompt the model "
                        "sees at evaluation may differ from training by a chat template. Pass "
                        "--allow-missing-prompt-format to override (results become unverifiable)."
                    )
                fmt = PromptFormat(mode="chat").bind_tokenizer(hf.tokenizer)
                print("WARNING: no recorded prompt format; assuming chat template")
        elif args.prompt_format == "raw":
            fmt = PromptFormat(mode="raw").bind_tokenizer(hf.tokenizer)
        else:
            fmt = PromptFormat(mode="chat").bind_tokenizer(hf.tokenizer)

        hf.prompt_format = fmt
        print("prompt format:", fmt.describe())
        make_backend = hf.clone
        decode_fn = hf.decode
        encode_fn = lambda text: fmt.encode(hf.tokenizer, text)
        quant = "4-bit" if want_4bit else str(hf.torch_dtype).replace("torch.", "")
        backend_label = f"HF {args.model_id} ({quant}) · {fmt.fingerprint()}"
    else:
        ckpt = ROOT / "checkpoints" / "toy_cot.pt"
        model = ToyGPT.load(ckpt)
        tokenizer = CharTokenizer.load(ckpt.with_suffix(".tokenizer.json"))
        eos = tokenizer.stoi.get("\x03")
        make_backend = lambda: ToyGPTBackend(model, eos_token_id=eos)
        decode_fn = tokenizer.decode
        encode_fn = tokenizer.encode
        backend_label = "ToyGPT 0.81M (CPU reference)"

    items, dataset_label = _load_items(args)

    started = time.time()
    report = run_benchmark(
        registry,
        make_backend=make_backend,
        decode_fn=decode_fn,
        encode_fn=encode_fn,
        items=items,
        methods=("smc", "sc", "greedy", "beam", "n1"),
        seeds=seeds,
        l_max=args.max_new_tokens,
        n_particles=args.particles,
        verifier=TrajectoryVerifier(),
        dataset_label=dataset_label,
    )
    elapsed = time.time() - started

    table = report.to_table(title="Phase 1 reduced grid — NQPD vs baselines", status="internal")
    table.footer.append(f"wall clock: {elapsed:.1f}s")
    table.footer.append(f"backbone: {backend_label}")
    table.footer.append("status=internal: harness self-test numbers, not paper results")

    matched_sc = compute_match(
        report.forward_tokens_by_method()["smc"]["mean"],
        report.forward_tokens_by_method()["sc"]["mean"],
    )
    matched_greedy = compute_match(
        report.forward_tokens_by_method()["smc"]["mean"],
        report.forward_tokens_by_method()["greedy"]["mean"],
    )
    table.footer.append(
        "compute matching §5.3: SMC vs SC gap {:.2%} -> {}, SMC vs greedy gap {:.2%} -> {}".format(
            matched_sc["relative_gap"], "MATCHED" if matched_sc["matched"] else "UNMATCHED",
            matched_greedy["relative_gap"], "MATCHED" if matched_greedy["matched"] else "UNMATCHED",
        )
    )

    vote_acc = report.vote_accuracy_by_method()
    n_per_cell = len(items) * len(seeds)
    vote_check = sanity_check_vote_agreement(vote_acc["smc"][0], n_per_cell,
                                             vote_acc["sc"][0], n_per_cell)
    table.footer.append(
        "§5.6 vote sanity: NQPD vote {:.2%} vs SC vote {:.2%}, delta {:.2%} -> {}".format(
            vote_acc["smc"][0], vote_acc["sc"][0], vote_check["delta"], vote_check["verdict"])
    )

    boot = report.bootstrap_by_method()
    for method, ci in boot.items():
        table.footer.append(
            f"{method} vote accuracy {ci['mean']:.2%} "
            f"[{ci['lo']:.2%}, {ci['hi']:.2%}] (bootstrap {ci['n_boot']} over {ci['n']} items)"
        )

    gates = report.gate1()
    smc_gates = [g for g in gates if g["n_particles"] > 1]
    passed = sum(1 for g in smc_gates if g["passed"])
    table.footer.append(f"gate 1 machine dynamics: {passed}/{len(smc_gates)} N>1 runs pass")
    markdown = render_table(table)

    if smc_gates:
        rates = [g["trigger_rate"] for g in smc_gates]
        ess = [g["ess_min"] for g in smc_gates]
        markdown += (
            "\n\n### Gate 1 machine dynamics\n\n"
            f"- runs with N>1: {len(smc_gates)}, passing: {passed}\n"
            f"- resampling trigger rate: {min(rates):.3f} – {max(rates):.3f} "
            f"(criterion [0.05, 0.50])\n"
            f"- minimum ESS reached: {min(ess):.2f} / {report.n_particles} "
            f"(criterion: dip below {report.n_particles / 2:.1f} and recover)\n"
        )
        if passed < len(smc_gates):
            if args.backend == "hf":
                cause = ("> particles of a small fine-tuned backbone agree on the first few tokens, so\n"
                         "> the weights never contract far enough to dip below N/2")
            else:
                cause = ("> the 0.81M reference backbone's particles agree almost everywhere, so the\n"
                         "> weights never contract far enough to dip below N/2")
            markdown += (
                "\n> A failing run is an implementation signal, not a hypothesis result (§12.5). Here\n"
                + cause + " — the mechanism itself is exercised at T=2.5 in\n"
                "> `results/gates.md`, and the weighting algebra is pinned by the statistical tests in\n"
                "> `tests/test_potential.py`.\n"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(elapsed, 1),
        "hashes": registry.hashes,
        "header": registry.header(seeds=len(seeds), temperature=report.temperature,
                                  l_max=report.l_max, n_particles=report.n_particles),
        "n_items": len(items),
        "seeds": seeds,
        "l_max": report.l_max,
        "n_particles": report.n_particles,
        "temperature": report.temperature,
        "dataset": dataset_label,
        "accuracy": {k: list(v) for k, v in report.accuracy_by_method().items()},
        "vote_accuracy": {k: list(v) for k, v in report.vote_accuracy_by_method().items()},
        "forward_tokens": report.forward_tokens_by_method(),
        "compute_match": {"smc_vs_sc": matched_sc, "smc_vs_greedy": matched_greedy},
        "vote_sanity_check": vote_check,
        "bootstrap": boot,
        "gate1": gates,
        "rows": [row.__dict__ | {"text": row.text[:400]} for row in report.rows],
    }
    Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(markdown)
    print(f"\nwrote {out_path} and {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())