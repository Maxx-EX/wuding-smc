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
import sys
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
    # `AutoTokenizer` resolves the wrapper class from a config.json `model_type` as well as from
    # the tokenizer files. Writing the same model_type here means the tokenizer resolves to the
    # same class in this directory and in the checkpoint directory — otherwise Qwen2Tokenizer's
    # own splitting regex would produce different ids in one of the two places.
    (out / "config.json").write_text(json.dumps({"model_type": "qwen2"}, indent=2), encoding="utf-8")
    print(f"tokenizer with vocab {len(fast)} saved to {out}")
    print("chat template:", CHAT_TEMPLATE.replace("\n", "\\n"))

    probe = fast.apply_chat_template(
        [{"role": "system", "content": "You are a careful math tutor."},
         {"role": "user", "content": rows[0]["question"]}],
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    print(f"probe prompt -> {len(probe)} tokens:", fast.decode(probe)[:120].replace("\n", " | "))

    # What matters is not how the freshly-built object tokenizes, but what the *directory*
    # resolves to — that is the class training and evaluation will both load.
    from transformers import AutoTokenizer

    first = AutoTokenizer.from_pretrained(str(out))
    second = AutoTokenizer.from_pretrained(str(out))
    probe_text = "Step 1: 19 - 9 = 10"
    a = first(probe_text, add_special_tokens=False)["input_ids"]
    b = second(probe_text, add_special_tokens=False)["input_ids"]
    if a != b:
        print(f"ERROR: two loads of {out} disagree: {a} != {b}", file=sys.stderr)
        return 1
    print(f"directory resolves to {type(first).__name__}; deterministic ids {a}")
    print("note: a qwen2 config.json selects Qwen2Tokenizer, which splits differently from the "
          "generic backend — training and evaluation now agree on that class")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())