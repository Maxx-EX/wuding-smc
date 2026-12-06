# Training

Two tracks. Only the first one was executed on the machine that built this package; the second is a reviewed entry
point that needs a GPU you have and this host does not.

---

## Track A — reference backbone (CPU, verified, ~140 s)

The point of this model is not capability. It is a *closed loop*: prompt → step-by-step CoT → `\boxed{}` → rule
verifier → answer extraction → accuracy, all runnable without a GPU, so every layer of the decoder can be checked
against something that has a right answer.

### Data

Synthetic arithmetic, generated deterministically by `wuding_smc/data/synthetic_cot.py`:

```
Q: What is 8 - 3?
A: Step 1: 8 - 3 = 5
Step 2: the answer is 5
\boxed{5}
```

- operands: `a ∈ [2, 19]`, `b ∈ [2, 9]`, subtraction normalized so `a ≥ b`; the corpus in `checkpoints/` covers
  `+` and `-` only (`"*"` is supported by the generator but the shipped model is out of distribution for it)
- every document ends with `\x03`, which is registered as the EOS token — without a terminator the model happily
  continues into the next problem and pollutes answer extraction
- splitting is by block, not by document; blocks are shuffled by a seeded generator

### Command

```bash
python3 training/train_toy_gpt.py \
    --steps 900 --batch-size 32 --n-layer 4 --n-head 4 --n-embd 128 \
    --block-size 96 --examples 2400 --data-seed 11 --train-seed 0 \
    --out checkpoints/toy_cot
```

### What the shipped run produced

| item | value |
|---|---|
| parameters | 808,576 |
| vocab | 39 (character-level) |
| steps / batch | 900 / 32 |
| lr schedule | 3e-3, 20-step warmup, cosine to 0 |
| wall clock | 137.4 s on 2 vCPU (torch 2.15.0+cpu) |
| loss | 3.7249 → 0.1214 (ma20 0.1217) |
| greedy accuracy | 87.5% on 24 held-out fixture items (3 seeds) |

Artifacts: `checkpoints/toy_cot.pt`, `toy_cot.tokenizer.json`, `toy_cot.meta.json` (the meta file records every
hyper-parameter and the data provenance string).

### Reproducing / regenerating

```bash
# re-train from scratch (overwrites the checkpoint)
python3 training/train_toy_gpt.py --steps 900 --batch-size 32 --n-layer 4 --n-embd 128 --examples 2400 \
    --out checkpoints/toy_cot

# export the same corpus as JSONL for the HF track
python3 training/train_toy_gpt.py --dump-jsonl data/cot_train.jsonl --examples 20000
```

If the checkpoint is absent, `tests/conftest.py` skips the four fixtures that need it instead of failing, so the
suite still tells you whether the framework itself is sound.

---

## Track A½ — the HF training path itself, executed on CPU

Track B below is the recipe for a 1B model on a GPU. Nobody could run it on this build host, which used to mean the
training script shipped unexecuted. It no longer does: the same file trains a 1M-parameter Qwen2 from scratch, on CPU,
and its output is decoded by SMC in the next command.

```bash
make train-tiny    # tokenizer -> 1600 steps -> merge -> save (~13 min on 2 vCPU)
make eval-tiny     # SMC / SC / greedy / beam / N=1 over the held-out set -> results/phase1_hf.md
```

What those two commands prove, precisely:

- `scripts/make_tiny_hf_fixture.py` builds a BPE tokenizer over the synthetic corpus with a Qwen2-shaped chat
  template, so `PromptFormat` records a fingerprint with real structure (not a stub).
- `training/train_hf_qlora.py --from-scratch qwen2` builds a `Qwen2Config` model, tokenizes `data/cot_train.jsonl`
  with prompt masking, trains, reports a **fixed probe batch** every 100 steps, then saves a checkpoint that
  `AutoModelForCausalLM.from_pretrained` reads back with `prompt_format.json` beside it.
- `scripts/run_phase1.py --backend hf` loads that directory, drives `HFBackend` with the real `DynamicCache`, and
  produces a full report with the bootstrap footer and §12.5 gate section.

{{TRACK_A_HALF_NUMBERS}}

Why the probe batch matters: during the first attempt at this run, the *training* loss fell to 0.003 while the saved
model could not answer a single training example (reloaded loss 8.3). Batch loss was hiding a model that had learned
only the first token. The `--probe-rows` / `--probe-every` pair scores a fixed set the optimizer is not currently
fitting; it is the cheapest available detector for that class of failure, which is exactly the failure a QLoRA run
on a real backbone can also have.

---

## Track B — real 1B backbone (QLoRA; the loop is verified, 4-bit is not)

`training/train_hf_qlora.py` is written for the §7.1 target class: a 1B GQA model, 4-bit weights, FP16 activations,
context 512.

```bash
pip install -r requirements-hf.txt
python3 training/train_toy_gpt.py --dump-jsonl data/cot_train.jsonl --examples 20000   # placeholder data

# 1) pre-flight — 20 seconds that save an afternoon
python3 scripts/check_training_data.py \
    --data data/cot_train.jsonl --model Qwen/Qwen2.5-1.5B-Instruct --max-len 512

# 2) train
python3 training/train_hf_qlora.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --data data/cot_train.jsonl \
    --out checkpoints/qwen25_1p5b_cot \
    --steps 3000 --batch-size 4 --grad-accum 8 --lr 2e-4
```

The pre-flight checks four things you cannot see from a loss curve: every completion contains `\boxed{}`; the
answer extractor recovers the same number the row declares; the tokenizer + prompt contract keep each example under
`--max-len`; and truncation, if any, does not cut the `\boxed{}` off. It exits non-zero on failure, so it can sit in
front of a training job in a shell chain.

### The prompt contract (do not skip)

`train_hf_qlora.py` builds prompts through `wuding_smc.prompting.PromptFormat` and writes `prompt_format.json`
(mode, system message, tokenizer chat-template hash, fingerprint) into the output directory. Evaluation
(`run_phase1.py --backend hf`) reads that file from the same directory and aborts on a mismatch or if it is missing.

Keep it. Do not hand-edit the system message between training and evaluation: the model is being scored on a prompt
it never saw, and nothing else in the pipeline can detect that.

Then evaluate through the same harness:

```bash
python3 scripts/run_phase1.py --backend hf --model-id checkpoints/qwen25_1p5b_cot \
    --dataset gsm8k --limit 200 --seeds 3
```

`--dataset` accepts `fixture | gsm8k | math500 | humaneval | jsonl`; a local path goes through `--data-path`, and
`--limit` is printed in the table footer so a subset can never be mistaken for the full split.

`--backend hf` loads through `wuding_smc.backends.hf.HFBackend`, so the decoder, verifier, metrics and KV accounting
are byte-for-byte the same code path that the CPU tests exercise.

### Configuration and expected cost

| item | value |
|---|---|
| quantization | NF4, double-quant, bf16 compute |
| LoRA | r=16, α=32, dropout 0.05, all attention + MLP projections |
| trainable params | ~20 M for a 1.5B model (≈1.3%) |
| VRAM | ~2.4 GB at batch 4 / seq 512 (4-bit base ≈0.9 GB + activations + LoRA grads) |
| throughput | ~1.2 s/step at batch 4 on a 4090-class card (estimate, not measured here) |
| loss mask | completion only (prompt tokens set to -100) |

### Three things that will bite you

1. `bitsandbytes` without a CUDA build fails at `prepare_model_for_kbit_training`, not at import.
2. Qwen2.5 has no pad token; the script sets `pad_token = eos_token`. Without it, batch > 1 raises.
3. Do not pack sequences. `\boxed{}` targets must stay per-example or the model learns to answer the previous
   question — the failure looks like "it always answers the first part of the batch".

### Honest status of this script and its adapter

The **training script** has never been run: this build host has no GPU and no `bitsandbytes`. It compiles, and every
format it writes is checked by `scripts/check_training_data.py`, but treat it as a reviewed starting point.

The **adapter it feeds** (`HFBackend`) *is* verified — 12 tests drive a real `transformers` `DynamicCache` through
prefill, particle duplication, permutation, truncation, KV accounting and a full `SMCDecoder` loop on a tiny randomly
initialised Qwen2 (see `docs/TEST_REPORT.md` §3). What remains unverified is exactly the two things only your GPU can
show: 4-bit loading and the training loop itself.

---

## Why not train a bigger model here?

Hardware. The build host is 2 vCPU / 3 GB with no GPU. A 1B model at 4-bit does not fit in RAM alongside the
framework, let alone train. The reference backbone exists precisely so that "the pipeline works" can be demonstrated
honestly instead of asserted.