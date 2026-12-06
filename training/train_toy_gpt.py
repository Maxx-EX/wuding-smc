"""Pretrain the reference backbone (ToyGPT) on the synthetic CoT arithmetic corpus.

This is the *training* tier of the repository (SPEC §10.1: PyTorch, LoRA-scale compute, no
CUDA kernels). It is small on purpose: a CPU-only run of a few hundred steps produces a model
that emits the step-numbered, \\boxed{}-terminated format, which is what the decoding harness,
the rule verifier and the answer extractor need in order to be exercised honestly.

Usage
-----
    python training/train_toy_gpt.py --steps 320 --out checkpoints/toy_cot

The script writes three artifacts:
    <out>.pt          model weights + config
    <out>.tokenizer.json
    <out>.meta.json   loss curve, data provenance, hyper-parameters (cited by results tables)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wuding_smc.backends.toy_gpt import CharTokenizer, ToyGPT, ToyGPTConfig  # noqa: E402
from wuding_smc.data.synthetic_cot import make_examples  # noqa: E402

SEPARATOR = "\n\n"
EOS_CHAR = "\x03"   # document terminator; becomes the model's eos_token_id


def build_corpus(n_examples: int, seed: int, ops: tuple[str, ...]) -> tuple[str, list[str]]:
    examples = make_examples(n_examples, seed=seed, ops=ops)
    docs = [e["prompt"] + e["completion"] for e in examples]
    # Every document is terminated, so the model learns to stop after \boxed{...} instead of
    # hallucinating the next question of the corpus.
    return "".join(doc + EOS_CHAR for doc in docs), docs


def pack(tokens: list[int], block_size: int) -> torch.Tensor:
    usable = (len(tokens) // block_size) * block_size
    data = torch.tensor(tokens[:usable], dtype=torch.long)
    return data.view(-1, block_size)


def get_batch(data: torch.Tensor, batch_size: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.randint(0, data.size(0), (batch_size,), generator=gen)
    block = data[idx]
    return block[:, :-1], block[:, 1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--block-size", type=int, default=96)
    ap.add_argument("--n-layer", type=int, default=3)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--examples", type=int, default=1600)
    ap.add_argument("--data-seed", type=int, default=11)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=str, default="checkpoints/toy_cot")
    ap.add_argument("--dump-jsonl", type=str, default=None,
                    help="write the training split as question/cot/answer JSONL and exit")
    args = ap.parse_args()

    if args.dump_jsonl:
        from wuding_smc.data.synthetic_cot import make_jsonl_rows, make_examples
        from wuding_smc.eval.datasets import load_jsonl  # noqa: F401  (round-trip check below)

        rows = make_jsonl_rows(make_examples(args.examples, seed=args.data_seed, ops=("+", "-")))
        out = Path(args.dump_jsonl)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                       encoding="utf-8")
        print(f"wrote {len(rows)} rows to {out}")
        return

    torch.set_num_threads(args.threads)
    random.seed(args.train_seed)
    torch.manual_seed(args.train_seed)
    gen = torch.Generator().manual_seed(args.train_seed)

    corpus, docs = build_corpus(args.examples, args.data_seed, ("+", "-"))
    tokenizer = CharTokenizer.from_text(corpus)
    token_ids = tokenizer.encode(corpus, strict=True)
    data = pack(token_ids, args.block_size)
    print(f"corpus: {len(docs)} docs, {len(corpus)} chars, vocab {tokenizer.vocab_size}, "
          f"{data.size(0)} blocks of {args.block_size}")

    cfg = ToyGPTConfig(vocab_size=tokenizer.vocab_size, n_layer=args.n_layer, n_head=args.n_head,
                       n_embd=args.n_embd, block_size=args.block_size)
    model = ToyGPT(cfg)
    print(f"parameters: {model.num_parameters() / 1e6:.3f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(10, args.steps // 20)

    loss_curve: list[float] = []
    started = time.time()
    model.train()
    for step in range(args.steps):
        lr = args.lr * (step + 1) / warmup if step < warmup else args.lr * 0.5 * (
            1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = get_batch(data, args.batch_size, gen)
        logits, _, _ = model(x, all_positions=True)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_curve.append(float(loss.item()))
        if step % 20 == 0 or step == args.steps - 1:
            recent = sum(loss_curve[-20:]) / len(loss_curve[-20:])
            print(f"step {step:4d}  loss {loss.item():.4f}  ma20 {recent:.4f}  "
                  f"lr {lr:.2e}  {time.time() - started:.1f}s")

    model.eval()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out.with_suffix(".pt"))
    tokenizer.save(out.with_suffix(".tokenizer.json"))
    out.with_suffix(".meta.json").write_text(json.dumps({
        "model": "ToyGPT (reference backbone, CPU)",
        "params": model.num_parameters(),
        "config": cfg.__dict__,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "eos_char": repr(EOS_CHAR),
        "data": {
            "generator": "wuding_smc.data.synthetic_cot.make_examples",
            "n_examples": args.examples,
            "data_seed": args.data_seed,
            "ops": ["+", "-"],
            "provenance": "synthetic harness fixture — NOT a benchmark dataset",
        },
        "loss_first": loss_curve[0],
        "loss_last": loss_curve[-1],
        "loss_ma20_last": sum(loss_curve[-20:]) / len(loss_curve[-20:]),
        "wall_clock_s": round(time.time() - started, 2),
    }, indent=2), encoding="utf-8")
    print(f"saved -> {out}.pt / .tokenizer.json / .meta.json")


if __name__ == "__main__":
    main()