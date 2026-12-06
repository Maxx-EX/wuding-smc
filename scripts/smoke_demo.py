#!/usr/bin/env python3
"""Smoke demo: one prompt end-to-end through the SMC decoder with the bundled reference backbone.

    python3 scripts/smoke_demo.py
    python3 scripts/smoke_demo.py --question "Q: What is 12 * 4?" --particles 8 --temperature 0.7

Prints the selected trajectory, every particle, the diagnostics and the verifier scores, so a
fresh install can be checked without running the test suite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wuding_smc.backends import CharTokenizer, ToyGPT, ToyGPTBackend  # noqa: E402
from wuding_smc.config import ConfigRegistry  # noqa: E402
from wuding_smc.decoder import SMCDecoder  # noqa: E402
from wuding_smc.metrics import extract_answer  # noqa: E402
from wuding_smc.verifier import TrajectoryVerifier, rank_and_select  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "toy_cot.pt"))
    ap.add_argument("--question", default="Q: What is 8 - 3?\nA:")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    tok_path = ckpt.with_suffix(".tokenizer.json")
    if not ckpt.exists() or not tok_path.exists():
        print(f"missing checkpoint: {ckpt}\nrun `python3 training/train_toy_gpt.py` first", file=sys.stderr)
        return 2

    model = ToyGPT.load(ckpt)
    tokenizer = CharTokenizer.load(tok_path)
    registry = ConfigRegistry.load(ROOT / "configs")
    spec = registry.decoding.replace(
        n_particles=args.particles,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    backend = ToyGPTBackend(model, eos_token_id=tokenizer.stoi.get("\x03"))
    decoder = SMCDecoder(backend, spec, decode_fn=tokenizer.decode)
    prompt = tokenizer.encode(args.question)
    out = decoder.generate(prompt, seed=args.seed)

    texts = out.particle_texts(tokenizer.decode)
    verifier = TrajectoryVerifier()
    scores = [verifier.score(t).score for t in texts]
    best = rank_and_select(scores, out.log_weights)

    print("=" * 78)
    print("configuration")
    print("=" * 78)
    print(registry.header(seeds=1, temperature=args.temperature,
                          l_max=args.max_new_tokens, n_particles=args.particles))
    print()
    print(f"question   : {args.question!r}")
    print(f"prompt len : {len(prompt)} tokens")
    print()
    print("=" * 78)
    print("selected trajectory")
    print("=" * 78)
    print(texts[best])
    print()
    print(f"extracted answer : {extract_answer(texts[best])!r}")
    print(f"verifier score   : {scores[best]:.3f}")
    print()
    print("=" * 78)
    print("particles")
    print("=" * 78)
    for i, (text, score) in enumerate(zip(texts, scores)):
        w = float(out.log_weights[i])
        mark = "*" if i == best else " "
        one_line = " ".join(text.split())[:88]
        print(f"{mark} [{i}] w={w:.4f} verify={score:.3f} len={int(out.particle_lengths[i]):3d} | {one_line}")
    print()
    print("=" * 78)
    print("diagnostics")
    print("=" * 78)
    summary = out.diagnostics.summary()
    for key in ("decoding_steps", "resampling_triggers", "trigger_rate", "ess_min",
                "ess_mean", "logw_std_max", "generated_forward_tokens"):
        if key in summary:
            print(f"{key:26s}: {summary[key]}")
    print()
    weights = out.log_weights.float()
    probs = torch.softmax(weights, dim=-1)
    print(f"normalized weight max    : {float(probs.max()):.4f}")
    print(f"effective sample size end: {float(1.0 / (probs ** 2).sum()):.2f} / {out.n_particles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())