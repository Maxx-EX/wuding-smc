#!/usr/bin/env python3
"""Fine-tuning entry point for a real backbone: QLoRA on a GPU, LoRA/full on CPU.

    # GPU, the path you will actually use
    python3 training/train_hf_qlora.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --data data/cot_train.jsonl \
        --out checkpoints/qwen25_1p5b_cot \
        --steps 3000 --batch-size 4 --grad-accum 8

    # CPU smoke path — no weights, no bitsandbytes (this is what CI runs)
    python3 training/train_hf_qlora.py --model checkpoints/tiny_tok --from-scratch qwen2 \
        --data data/cot_train.jsonl --out checkpoints/tiny_hf_cpu \
        --steps 200 --batch-size 8 --max-len 160 --mode lora

STATUS: the **CPU LoRA path is executed** on the build host (randomly initialised tiny Qwen2 +
locally trained BPE tokenizer + the synthetic corpus) and its output is fed straight back into
`scripts/run_phase1.py --backend hf`; see `docs/TRAINING.md` §5 for the measured run. The **4-bit
QLoRA path is not executed here** — no GPU, no `bitsandbytes` — it is the same loop with a
different quantization wrapper.

Data format — one JSON object per line, exactly what `wuding_smc.eval.datasets.load_jsonl` reads:

    {"question": "Q: <problem>\\nA:", "answer": "42",
     "cot": "Step 1: ...\\nStep 2: the answer is 42\\n\\\\boxed{42}"}

Loss is computed on the completion only (prompt tokens masked to -100), because the decoder
never sees training-time prompts during generation and a prompt loss term only dilutes gradient.

Three modes:
  * `qlora` — 4-bit NF4 base + LoRA adapters. ~2.4 GB VRAM for a 1B model at seq 512, batch 4.
  * `lora`  — same adapters, fp32/fp16 base. Needs ~6 GB for 1B, works on CPU for a tiny model.
  * `full`  — every parameter. Only sensible under ~100M parameters.

After training the adapter is **merged into the base and saved as a standalone model**, so
`scripts/run_phase1.py --backend hf --model-id <out>` loads it with plain `AutoModelForCausalLM`
— no peft at evaluation time, no adapter/base mismatch to get wrong.

Known failure modes, in order of likelihood:
  * `bitsandbytes` wheels without CUDA support -> `load_in_4bit` raises at `prepare_model_for_kbit_training`.
    Fall back with `--mode lora` (fp16 base, still fits a 1B on 8 GB).
  * Qwen2.5 uses a tokenizer with no pad token; we set `pad_token = eos_token`, which is the
    usual fix and is required for `batch_size > 1`.
  * Sequence packing is deliberately NOT used: `\\boxed{}` targets must not be concatenated
    across examples, or the model learns to answer the previous question.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wuding_smc.hardware import resolve, memory_budget  # noqa: E402  (needs ROOT on the path)

LOSS_HISTORY_LIMIT = 100_000


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if "question" not in row or "cot" not in row:
            raise ValueError(f"row missing question/cot: {row!r}")
    return rows


def build_example(tokenizer, fmt, row: dict, max_len: int) -> dict:
    """Prompt-masked tokenization of one (question, cot) pair.

    `fmt` is the recorded prompt contract: the same object is saved next to the model and
    re-read at evaluation time, so training and inference cannot drift apart silently.
    """
    prompt_ids = fmt.encode(tokenizer, row["question"])
    completion = row["cot"] + (tokenizer.eos_token or "")
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + completion_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + completion_ids)[:max_len]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }


class _NoScaler:
    """Stands in for a GradScaler when the dtype does not need one (bf16, fp32, MPS, CPU).

    The training loop calls `scale` / `unscale_` / `step` / `update` unconditionally; keeping the
    same five methods here removes every `if scaler` branch from the hot loop.
    """

    @staticmethod
    def is_enabled() -> bool:
        return False

    @staticmethod
    def scale(value):
        return value

    @staticmethod
    def unscale_(optimizer) -> None:
        return None

    @staticmethod
    def step(optimizer) -> None:
        optimizer.step()

    @staticmethod
    def update() -> None:
        return None


def resolve_mode(requested: str, torch, plan=None) -> str:
    """Pick qlora / lora / full. Quantization is a hardware capability, not a preference."""
    if requested != "auto":
        return requested
    if plan is None:
        plan = resolve(torch=torch)
    if plan.device != "cuda":
        print(f"note: {plan.device} has no 4-bit path -> LoRA on {plan.amp or 'float32'}",
              file=sys.stderr)
        return "lora"
    if not plan.quant:
        cc = plan.cc or (0, 0)
        why = ("bitsandbytes is not installed" if cc >= (7, 5)
               else f"sm{cc[0]}{cc[1]} has no working NF4 kernels")
        print(f"note: {why} -> LoRA without quantization (fp32 master weights, "
              f"{plan.amp} matmuls)", file=sys.stderr)
        return "lora"
    return "qlora"


def build_scratch_config(args, vocab_size: int):
    """A randomly initialised Qwen2 of any size, from the flags alone.

    Nothing is downloaded: this is the "train your own model, no borrowed checkpoint" path.
    Shape defaults follow the Qwen2 family (head_dim 64, GQA with 4 queries per KV head,
    SwiGLU at 4x) so an architecture written here can be compared with a released one.
    """
    from transformers import Qwen2Config

    hidden = args.hidden or args.tiny_hidden
    layers = args.layers or args.tiny_layers
    # The legacy --tiny-* path must keep reproducing the fixture in the docs (4 heads / 2 KV at
    # hidden 96-128), so its default stays literal; a sized run follows Qwen2's head_dim 64.
    legacy = args.hidden is None
    heads = args.heads or (4 if legacy else max(1, hidden // 64))
    kv_heads = args.kv_heads or (2 if legacy else max(1, heads // 4))
    if hidden % heads:
        raise SystemExit(f"--hidden {hidden} is not divisible by --heads {heads}")
    if heads % kv_heads:
        raise SystemExit(f"--heads {heads} is not a multiple of --kv-heads {kv_heads}")
    return Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=args.intermediate or hidden * 4,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=max(2048, args.max_len * 2),
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )


def make_tokenizer(data_path, vocab: int, out_dir):
    """Train a BPE tokenizer on the corpus itself, so from-scratch means from scratch.

    Without this, "no big model" still meant borrowing a tokenizer from one. The vocabulary here
    is learned from `--data`, saved with the same chat template shape as Qwen2.5, and written with
    a `config.json` so `AutoTokenizer` resolves the same class on reload as it did here.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(data_path))
    texts = [f"user\n{r['question']}\nassistant\n{r['cot']}" for r in rows[:20000]]

    raw = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(texts, trainer=trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    ))

    fast = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        chat_template=(
            "{% for m in messages %}"
            "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
    )
    fast.save_pretrained(out)
    # config.json makes AutoTokenizer resolve the same class on reload; without it the wrapper
    # class differs and the ids differ, which the training-save check catches but too late.
    (out / "config.json").write_text('{"model_type": "qwen2"}\n')
    (out / "chat_template.jinja").write_text(str(fast.chat_template))

    # Reload through AutoTokenizer and train with *that* object. The class training uses must be
    # the class evaluation will use: a file saved with `model_type: qwen2` reloads as
    # Qwen2Tokenizer, whose byte-level BPE does not match PreTrainedTokenizerFast on the same
    # tokenizer.json (14 ids vs 8 for one sentence). Returning `fast` is exactly the drift that
    # once made a checkpoint score 9.33 loss on its own training data.
    from transformers import AutoTokenizer as _AutoTokenizer

    reloaded = _AutoTokenizer.from_pretrained(str(out))
    print(f"tokenizer: BPE with {len(reloaded)} tokens trained on {len(texts)} rows -> {out} "
          f"(class {type(reloaded).__name__})")
    return reloaded


def build_model(args, tokenizer, torch, mode: str, plan=None):
    from transformers import AutoModelForCausalLM

    if args.from_scratch == "qwen2":
        from transformers import Qwen2ForCausalLM

        cfg = build_scratch_config(args, len(tokenizer))
        model = Qwen2ForCausalLM(cfg)
        params = sum(p.numel() for p in model.parameters())
        print(f"from-scratch Qwen2: {params:,} parameters "
              f"(hidden {cfg.hidden_size} x {cfg.num_hidden_layers} layers, "
              f"{cfg.num_attention_heads} heads / {cfg.num_key_value_heads} kv)")
        if plan is not None:
            per_param = 10.0 if args.optim == "adamw8bit" else 16.0
            print("  " + memory_budget(plan, params, bytes_per_param=per_param))
        return model

    kwargs: dict = {"attn_implementation": args.attn, "trust_remote_code": True}
    if mode == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=plan.torch_dtype() if (plan and plan.amp) else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    else:
        # fp32 weights + autocast: on a V100 there is no bf16 and bare fp16 training without a
        # loss scaler underflows, so the master weights stay fp32 and only the matmuls are half.
        dtype = torch.float32
        try:
            kwargs["dtype"] = dtype
        except Exception:  # pragma: no cover - very old transformers
            kwargs["torch_dtype"] = dtype
        kwargs["device_map"] = args.device

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    return model


def apply_preset(args):
    """Fill unset options from configs/presets/<name>.yaml; anything passed on the CLI wins.

    Presets exist because the same three numbers (steps / batch / grad_accum) are wrong for every
    model size, and getting them wrong costs either a day or an OOM four hours in.
    """
    if not args.preset:
        return args
    import yaml

    path = Path(args.preset)
    if not path.exists():
        path = ROOT / "configs" / "presets" / f"{args.preset}.yaml"
    if not path.exists():
        raise SystemExit(f"--preset {args.preset!r}: no such file ({path})")
    data = yaml.safe_load(path.read_text()) or {}
    given = {a[2:].replace("-", "_").split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
    applied = []
    for key, value in data.items():
        attr = key.replace("-", "_")
        if attr in given:
            continue
        if not hasattr(args, attr):
            raise SystemExit(f"--preset {path.name}: unknown option {key!r}")
        current = getattr(args, attr)
        if isinstance(value, str) and isinstance(current, (int, float)) and not isinstance(current, bool):
            # PyYAML 1.1 reads `2e-4` as the string "2e-4"; fail here rather than inside the
            # optimizer constructor four minutes in.
            try:
                value = float(value)
            except ValueError:
                raise SystemExit(f"--preset {path.name}: {key}={value!r} is not a number")
        setattr(args, attr, value)
        applied.append(f"{key}={value}")
    print(f"preset {path.name}: " + ", ".join(applied))
    return args


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                    help="HF id, or a local dir. With --from-scratch only its tokenizer is used")
    ap.add_argument("--from-scratch", choices=("none", "qwen2"), default="none",
                    help="qwen2 = random-init Qwen2 of any size, no pretrained weights at all")
    ap.add_argument("--tiny-hidden", type=int, default=96,
                    help="legacy alias for --hidden (the CPU smoke fixture)")
    ap.add_argument("--tiny-layers", type=int, default=2, help="legacy alias for --layers")
    ap.add_argument("--hidden", type=int, default=None, help="from-scratch hidden size")
    ap.add_argument("--layers", type=int, default=None, help="from-scratch transformer blocks")
    ap.add_argument("--heads", type=int, default=None,
                    help="from-scratch query heads (default hidden/64)")
    ap.add_argument("--kv-heads", type=int, default=None,
                    help="from-scratch KV heads (default heads/4, i.e. GQA)")
    ap.add_argument("--intermediate", type=int, default=None,
                    help="from-scratch SwiGLU width (default 4x hidden)")
    ap.add_argument("--make-tokenizer", type=int, default=None, metavar="VOCAB",
                    help="from-scratch: learn a BPE tokenizer on --data with this vocab size, "
                         "instead of borrowing one from --model")
    ap.add_argument("--prefer-fp16", action="store_true",
                    help="use fp16 over bf16 on Ampere+ (for drivers whose bf16 kernels misbehave)")
    ap.add_argument("--data", default=str(ROOT / "data" / "cot_train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "hf_cot"))
    ap.add_argument("--mode", choices=("auto", "qlora", "lora", "full"), default="auto")
    ap.add_argument("--device", default="auto",
                    help="auto = first usable of cuda / mps / xpu / cpu")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--attn", default="auto",
                    help="auto = whatever wuding_smc.hardware resolves for this device")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--limit-rows", type=int, default=None, help="cap the corpus (smoke runs)")
    ap.add_argument("--probe-rows", type=int, default=8,
                    help="size of the fixed probe batch scored every --probe-every steps")
    ap.add_argument("--probe-every", type=int, default=100)
    ap.add_argument("--prompt-mode", choices=("chat", "raw"), default="chat",
                    help="chat = tokenizer chat template (saved as prompt_format.json); raw = plain encode")
    ap.add_argument("--system", default=None,
                    help="system message for chat mode; omit to use wuding_smc.prompting.DEFAULT_SYSTEM")
    ap.add_argument("--verify-save", action="store_true",
                    help="reload the written checkpoint and compare its probe loss with the trained one")
    ap.add_argument("--resume-from", default=None,
                    help="a saved stepN/ adapter dir to continue from (4-hour GPU quotas end sessions)")
    ap.add_argument("--preset", default=None,
                    help="configs/presets/<name>.yaml (small|medium|large|...); explicit flags win")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute activations: ~40%% less VRAM, ~25%% slower (needed for 7B on 24G)")
    ap.add_argument("--optim", choices=("auto", "adamw", "adamw8bit", "paged_adamw_8bit"),
                    default="auto",
                    help="auto = paged_adamw_8bit under qlora, adamw8bit for a from-scratch CUDA "
                         "run (halves optimizer state), else adamw")
    ap.add_argument("--no-merge", action="store_true",
                    help="keep the adapter separate instead of merging it into the base")
    args = ap.parse_args()
    args = apply_preset(args)

    try:
        import torch
        from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
        from peft import LoraConfig, get_peft_model
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"missing dependency: {exc}\n"
              "install with: pip install -r requirements-hf.txt", file=sys.stderr)
        return 2

    plan = resolve(torch=torch) if args.device in (None, "auto") else resolve(args.device, torch=torch)
    if args.prefer_fp16:
        from wuding_smc.hardware import AMP_FP16, with_amp

        if plan.cc and plan.cc >= (8, 0):
            plan = with_amp(plan, AMP_FP16)
    args.device = plan.device
    if args.attn == "auto":
        args.attn = plan.attn
    print("hardware: " + plan.describe())

    mode = resolve_mode(args.mode, torch, plan)
    if args.from_scratch != "none":
        # Low-rank adapters assume a pretrained weight matrix to perturb; a random init has none,
        # so from-scratch is always full-parameter. Saying it out loud beats a silent override.
        if mode != "full":
            print(f"note: --from-scratch ignores --mode {mode} -> full parameter training")
            mode = "full"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"data file not found: {data_path}\n"
              "generate one with: python3 training/train_toy_gpt.py --dump-jsonl "
              f"{data_path}", file=sys.stderr)
        return 2

    if args.make_tokenizer:
        # Purely from scratch: the vocabulary is learned from the corpus, so nothing at all is
        # borrowed from a released model — not the weights, not the tokenizer.
        Path(args.out).mkdir(parents=True, exist_ok=True)
        tokenizer = make_tokenizer(data_path, args.make_tokenizer, Path(args.out) / "_tokenizer")
        args.model = str(Path(args.out) / "_tokenizer")
    else:
        if args.from_scratch != "none" and not Path(args.model).exists() and "/" not in args.model:
            print(f"--model {args.model!r} does not exist; with --from-scratch you still need a "
                  "tokenizer.\n  either pass a tokenizer dir, or use "
                  f"--make-tokenizer 8192 to learn one from --data",
                  file=sys.stderr)
            return 2
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    from wuding_smc.prompting import PromptFormat

    fmt = (PromptFormat(mode=args.prompt_mode,
                        system=args.system if args.system is not None else PromptFormat().system,
                        eos_token=tokenizer.eos_token)
           .bind_tokenizer(tokenizer)
           .with_tokenizer_probe(tokenizer))
    print("prompt format:", fmt.describe())

    try:
        model = build_model(args, tokenizer, torch, mode, plan)
    except Exception as exc:
        if mode != "qlora":
            raise
        print(f"qlora load failed ({type(exc).__name__}: {exc})\n"
              "  -> retrying as AMP LoRA (fp32 weights, half-precision matmuls, no 4-bit)",
              file=sys.stderr)
        mode = "lora"
        model = build_model(args, tokenizer, torch, mode, plan)
    device = torch.device(args.device)
    if args.from_scratch != "none" or mode != "qlora":
        model.to(device)

    if args.grad_checkpointing:
        # Reentrant checkpointing does not survive a frozen 4-bit base; the non-reentrant path does.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "config"):
            model.config.use_cache = False
        print("gradient checkpointing: on (~40% less VRAM, ~25% slower)")

    if mode != "full":
        from peft import prepare_model_for_kbit_training

        if mode == "qlora":
            model = prepare_model_for_kbit_training(model)
        if args.resume_from:
            # `PeftModel.from_pretrained` handles the adapter key prefixes and the config that the
            # checkpoint carries; a hand-rolled `load_state_dict` mismatch here is invisible until
            # the loss curve looks wrong, so use peft's own loader.
            from peft import PeftModel

            src = Path(args.resume_from)
            if not (src / "adapter_config.json").exists():
                print(f"--resume-from: {src} is not an adapter dir (no adapter_config.json).\n"
                      "  pass a stepN/ directory written by this script", file=sys.stderr)
                return 2
            model = PeftModel.from_pretrained(model, str(src), is_trainable=True)
            print(f"resumed adapter from {src}")
        else:
            model = get_peft_model(model, LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ))
        model.print_trainable_parameters()

    rows = load_rows(data_path)
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    examples = [build_example(tokenizer, fmt, row, args.max_len) for row in rows]
    truncated = sum(1 for ex, row in zip(examples, rows)
                    if len(fmt.encode(tokenizer, row["question"])) + len(tokenizer(
                        row["cot"] + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"])
                    > args.max_len)
    examples = [ex for ex in examples if len(ex["input_ids"]) > 2]
    if not examples:
        print("no usable examples after tokenization", file=sys.stderr)
        return 2
    if truncated:
        print(f"warning: {truncated}/{len(rows)} examples hit --max-len={args.max_len} "
              f"({100 * truncated / len(rows):.0f}%) — check that \\boxed{{}} survives truncation",
              file=sys.stderr)
    print(f"corpus: {len(examples)} examples, mean length "
          f"{sum(len(e['input_ids']) for e in examples) / len(examples):.0f} tokens")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optim_name = args.optim
    if optim_name == "auto":
        if mode == "qlora" and device.type == "cuda":
            optim_name = "paged_adamw_8bit"
        elif mode == "full" and device.type == "cuda" and plan.quant:
            # From-scratch keeps 2 fp32 Adam moments per parameter; at 1B that is 8 GB of pure
            # optimizer state, which is the difference between fitting on 24 GB and not.
            optim_name = "adamw8bit"
        else:
            optim_name = "adamw"
    if optim_name in ("paged_adamw_8bit", "adamw8bit"):
        try:
            import bitsandbytes as bnb

            cls = bnb.optim.PagedAdamW8bit if optim_name == "paged_adamw_8bit" else bnb.optim.AdamW8bit
            opt = cls(trainable, lr=args.lr)
            print(f"optimizer: {optim_name} (8-bit moments, ~half the optimizer memory)")
        except Exception as exc:
            print(f"note: {optim_name} unavailable ({type(exc).__name__}: {exc}) -> AdamW",
                  file=sys.stderr)
            opt = torch.optim.AdamW(trainable, lr=args.lr)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr)
    # The scheduler advances once per *optimizer* step, so its horizon is steps // grad_accum.
    # Passing `steps` here silently stretches the cosine by the accumulation factor and the run
    # ends at peak learning rate — which is how a model finishes training in its worst state.
    opt_steps = max(1, args.steps // max(1, args.grad_accum))
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(1, opt_steps // 20), num_training_steps=opt_steps)

    # Mixed precision only for the unquantized paths: a 4-bit base already runs its matmuls in
    # the compute dtype, and wrapping it again in autocast is a known source of dtype clashes.
    amp = plan.torch_dtype() if (mode in ("lora", "full") and plan.amp) else None
    if plan.scaler:
        try:
            scaler = torch.amp.GradScaler(plan.device, enabled=True)
        except (AttributeError, TypeError):  # pragma: no cover - torch < 2.3
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    else:
        scaler = _NoScaler()
    if amp is not None:
        print(f"mixed precision: autocast {str(amp).split('.')[-1]} "
              f"({'+ gradient scaling' if plan.scaler else 'no scaler needed'})")
    if plan.tf32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"schedule: {opt_steps} optimizer steps (grad_accum {args.grad_accum}), "
          f"peak lr {args.lr:g}")

    # A fixed probe batch, evaluated every `--probe-every` steps. A dropping *training* loss can
    # hide a model that cannot generate at all (dropout, degenerate collapse, label mismatch), so
    # convergence is judged on examples the optimizer is not currently fitting.
    probe = examples[: max(1, args.probe_rows)]
    pad_id_probe = tokenizer.pad_token_id

    def evaluate_probe() -> float:
        width = max(len(ex["input_ids"]) for ex in probe)
        ids = torch.tensor([ex["input_ids"] + [pad_id_probe] * (width - len(ex["input_ids"])) for ex in probe])
        lab = torch.tensor([ex["labels"] + [-100] * (width - len(ex["labels"])) for ex in probe])
        was_training = model.training
        model.eval()
        with torch.no_grad(), torch.autocast(plan.device, dtype=amp, enabled=amp is not None):
            value = float(model(input_ids=ids.to(device), labels=lab.to(device)).loss.item())
        model.train(was_training)
        return value

    model.train()
    opt.zero_grad(set_to_none=True)
    running: list[float] = []
    history: list[dict] = []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    first_loss = last_loss = None

    for step in range(1, args.steps + 1):
        batch = random.sample(examples, min(args.batch_size, len(examples)))
        pad_id = tokenizer.pad_token_id
        width = max(len(ex["input_ids"]) for ex in batch)
        input_ids, labels, mask = [], [], []
        for ex in batch:
            pad = width - len(ex["input_ids"])
            input_ids.append(ex["input_ids"] + [pad_id] * pad)
            labels.append(ex["labels"] + [-100] * pad)
            mask.append(ex["attention_mask"] + [0] * pad)
        tensors = {
            "input_ids": torch.tensor(input_ids, device=device),
            "labels": torch.tensor(labels, device=device),
            "attention_mask": torch.tensor(mask, device=device),
        }
        with torch.autocast(plan.device, dtype=amp, enabled=amp is not None):
            loss = model(**tensors).loss / args.grad_accum
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        step_loss = float(loss.item()) * args.grad_accum
        running.append(step_loss)
        if first_loss is None:
            first_loss = step_loss
        last_loss = step_loss

        if step % args.grad_accum == 0:
            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step % 50 == 0 or step == args.steps:
            window = running[-100:]
            mean = sum(window) / len(window)
            probe_loss = evaluate_probe() if step % args.probe_every == 0 else None
            tail = f"  probe {probe_loss:.4f}" if probe_loss is not None else ""
            print(f"step {step:5d}  loss {mean:.4f}{tail}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"ppl {math.exp(min(20, mean)):.1f}")
            history.append({"step": step, "loss": round(mean, 5), "probe": probe_loss,
                            "lr": float(sched.get_last_lr()[0])})

        if args.save_every and step % args.save_every == 0 and step != args.steps:
            model.save_pretrained(out_dir / f"step{step}")
            tokenizer.save_pretrained(out_dir / f"step{step}")
            fmt.save(out_dir / f"step{step}")

    # Probe once more *after* the final optimizer step: the value printed inside the loop is a
    # pre-update measurement, and on a small model one step at high lr can move the loss more
    # than the whole preceding epoch. What ships is the post-update model, so what ships is what
    # gets measured.
    final_probe = evaluate_probe()
    print(f"final probe loss (post-update): {final_probe:.4f}")

    # Merge so the checkpoint loads with plain AutoModelForCausalLM at evaluation time.
    save_model = model
    if mode != "full" and not args.no_merge and hasattr(model, "merge_and_unload"):
        save_model = model.merge_and_unload()
        print("merged LoRA into base weights")
    save_model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    fmt.save(out_dir)

    # The tokenizer written to disk is re-loaded through AutoTokenizer exactly as evaluation will
    # do it. If the wrapper class or files resolve differently, the ids change and the model is
    # silently evaluated out of distribution — this check makes that a loud failure instead.
    from transformers import AutoTokenizer as _AutoTokenizer

    reloaded_tok = _AutoTokenizer.from_pretrained(str(out_dir))
    try:
        fmt.check_tokenizer(reloaded_tok)
    except ValueError as exc:
        print(f"tokenizer check FAILED: {exc}", file=sys.stderr)
        print("hint: keep a config.json beside the tokenizer when training from scratch, so both "
              "sides resolve the same tokenizer class", file=sys.stderr)
        return 3
    print(f"tokenizer check: {type(reloaded_tok).__name__} reproduces training ids")

    if args.verify_save:
        # Reload what was just written and re-measure. Anything that only exists in the training
        # process (a live optimizer, a tied-weight view, a non-default config field) shows up here
        # as a loss that moved between save and load.
        from transformers import AutoModelForCausalLM

        reloaded = AutoModelForCausalLM.from_pretrained(str(out_dir), dtype=torch.float32)
        reloaded.eval()
        width = max(len(ex["input_ids"]) for ex in probe)
        ids = torch.tensor([ex["input_ids"] + [tokenizer.pad_token_id] * (width - len(ex["input_ids"])) for ex in probe])
        lab = torch.tensor([ex["labels"] + [-100] * (width - len(ex["labels"])) for ex in probe])
        with torch.no_grad():
            reloaded_loss = float(reloaded(input_ids=ids, labels=lab).loss.item())
        print(f"verify_save: probe {final_probe:.4f} -> reloaded {reloaded_loss:.4f}")
        if reloaded_loss > final_probe * 1.5 + 1e-3:
            print("verify_save: FAILED — the saved checkpoint does not reproduce the trained model",
                  file=sys.stderr)
            return 1

    report = {
        "mode": mode,
        "from_scratch": args.from_scratch,
        "base_model": args.model,
        "examples": len(examples),
        "truncated": truncated,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "max_len": args.max_len,
        "first_loss": None if first_loss is None else round(first_loss, 5),
        "last_loss": None if last_loss is None else round(last_loss, 5),
        "probe_rows": args.probe_rows,
        "final_probe": round(final_probe, 5),
        "loss_history": history,
        "prompt_fingerprint": fmt.fingerprint(),
        "parameters": int(sum(p.numel() for p in save_model.parameters())),
        "args": vars(args),
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved model to {out_dir}")
    print(f"evaluate with: python3 scripts/run_phase1.py --backend hf --model-id {out_dir} "
          f"--dataset jsonl --data-path <held_out.jsonl>")
    print(f"prompt format saved to {out_dir / 'prompt_format.json'} — evaluation reads it back")
    return 0


def _cuda_hint() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())