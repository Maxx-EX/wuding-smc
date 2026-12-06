#!/usr/bin/env python3
"""Build the CPU smoke fixture: a small BPE tokenizer over the synthetic corpus.

Why this exists: the training loop must be runnable without downloading a 1B checkpoint or
having a GPU. With this tokenizer plus `train_hf_qlora.py --from-scratch qwen2`, the whole
train -> save -> SMC-evaluate chain executes on 2 CPU cores in about a minute, so the path the
user will take on a GPU is exercised end to end at least in its mechanics.

    python3 scripts/make_tiny_hf_fixture.py --out checkpoints/tiny_tok --vocab 512

The tokenizer carries the same chat template shape as Qwen2.5 (`<|im_start|>` / `<|im_end|>`),
so `wuding_smc.prompting` records a realistic fingerprint and the prompt contract is tested
against a chat template that actually has structure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]

CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cot_train.jsonl")
    ap.add_argument("--out", default="checkpoints/tiny_tok")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--limit", type=int, default=800)
    args = ap.parse_args()

    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit]
    texts = [f"user\n{r['question']}\nassistant\n{r['cot']}" for r in rows]

    tok = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|im_end|>",
        bos_token="<|im_start|>",
        unk_token="<|endoftext|>",
        pad_token="<|im_end|>",
        chat_template=CHAT_TEMPLATE,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(out)
    print(f"tokenizer with vocab {len(fast)} saved to {out}")
    print("chat template:", CHAT_TEMPLATE.replace("\n", "\\n"))

    probe = fast.apply_chat_template(
        [{"role": "system", "content": "You are a careful math tutor."},
         {"role": "user", "content": rows[0]["question"]}],
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    print(f"probe prompt -> {len(probe)} tokens:", fast.decode(probe)[:120].replace("\n", " | "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())