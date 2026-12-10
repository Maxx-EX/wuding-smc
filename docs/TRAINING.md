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

Track A½ actually executed (`checkpoints/tiny_hf_cpu`, CPU only, no GPU):

| | |
|---|---|
| parameters | 1,028,608 (Qwen2, hidden 128, 4 layers, 4 heads / 2 KV heads, vocab 339) |
| corpus | 1,200 rows from `data/cot_train.jsonl`, prompt tokens masked, max_len 192 |
| schedule | 1,600 optimizer steps, batch 24, no grad-accum, lr 3e-3 cosine (80 warmup, horizon 1,600), seed 11 |
| wall clock | ~6 min on 2 vCPU |
| train loss | 5.85889 (step 0) → 0.01459 (step 1,599) |
| fixed probe (100 rows, post-update) | 5.87 → **0.0064** |
| reload check (`--verify-save`) | probe 0.0064 → reloaded 0.0064 |
| tokenizer check | `Qwen2Tokenizer reproduces training ids` |
| held-out greedy, 24 rows never trained on | **23 / 24 = 95.8 %** |

The held-out number is the one to read carefully. It is **not** arithmetic ability: the eval set is the same
`(a op b)` template with different operands, drawn from a disjoint seed, and the model has learned the template
plus the addition/subtraction tables it saw. What it does prove is that the whole chain — tokenizer, prompt
format, training loop, save, reload, `HFBackend` incremental decode, scoring — is consistent end to end, because
a link broken anywhere in that chain shows up as text that is not even the right shape. Every earlier failure
in this section did exactly that.

Numbers from the same script on a real backbone will differ in every row; the rows themselves are the checklist.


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

### Five things that will bite you

1. `bitsandbytes` without a CUDA build fails at `prepare_model_for_kbit_training`, not at import.
2. Qwen2.5 has no pad token; the script sets `pad_token = eos_token`. Without it, batch > 1 raises.
3. Do not pack sequences. `\boxed{}` targets must stay per-example or the model learns to answer the previous
   question — the failure looks like "it always answers the first part of the batch".
4. **The tokenizer wrapper class, not just the tokenizer file.** `AutoTokenizer.from_pretrained(dir)` resolves its
   class from `config.json`'s `model_type` as well as from `tokenizer.json`. A `model_type: qwen2` directory selects
   `Qwen2Tokenizer`, which has its own splitting regex; the same `tokenizer.json` in a directory *without* a config
   loads as the generic backend and produces different ids for the same text. This was found here: a checkpoint's
   tokenizer encoded `"Step 1: 19 - 9 = 10"` as 14 ids where training had produced 8, and the reloaded model scored
   a loss of 9.3 on its own training rows. The script now records a tokenizer probe inside `prompt_format.json` and
   re-checks it after saving and at load time (`PromptFormat.check_tokenizer`), so this class of drift fails loudly.
5. **`model.generate()` without `attention_mask` silently changes the answer.** On `transformers` 5.26 a one-row
   `generate(input_ids)` call passed no mask, and `Qwen2ForCausalLM` then produced a different continuation than the
   same weights did through prefill-plus-incremental-step: `"4 - 2"` answered `5` instead of `2`, and one run scored
   8 % where the framework scored 96 % on the same checkpoint. Passing `attention_mask=torch.ones_like(input_ids)`
   restores the correct output. Nothing in this framework calls `generate()` — `HFBackend` and every baseline drive
   `prefill`/`step` — but your own evaluation scripts probably do. `tests/test_hf_backend.py` pins the equivalence
   between the two paths so the adapter cannot drift into the broken one.

### Honest status of this script and its adapter

The **training loop is executed** on CPU (Track A½): the data path, prompt contract, masked loss, scheduler,
probe evaluation, merge-and-save and tokenizer round-trip check all run, and `--verify-save` reloads the written
checkpoint and compares its loss with the trained one. What is *not* executed is 4-bit quantization and a 1B-scale
run — no GPU, no `bitsandbytes` on this host.

The **adapter it feeds** (`HFBackend`) *is* verified — 12 tests drive a real `transformers` `DynamicCache` through
prefill, particle duplication, permutation, truncation, KV accounting and a full `SMCDecoder` loop on a tiny randomly
initialised Qwen2 (see `docs/TEST_REPORT.md` §3). What remains unverified is exactly the two things only your GPU can
show: 4-bit loading and the training loop itself.

---

## One command on the GPU box: `python3 train.py`

```bash
python3 train.py --list            # the presets and what each assumes
python3 train.py small             # 1.5B, the safest first real run
python3 train.py medium            # 7B in 4-bit on 24 GB
python3 train.py large             # 14B in 4-bit on 24 GB
python3 train.py cpu               # no GPU: the same loop on the 1M model
python3 train.py medium --resume   # continue from the newest stepN/
```

Fetch the weights once into a persistent directory (ModelScope first, then `HF_ENDPOINT` mirror),
so a paid session never spends its first ten minutes downloading:

```bash
python3 scripts/fetch_model.py Qwen/Qwen2.5-7B-Instruct --out models/qwen7b
python3 train.py medium --model models/qwen7b
```

It runs five stages and stops at the first one that is not clean: machine report (python / torch /
GPU / free VRAM / bf16), preflight on the corpus, training, a self-check of the written checkpoint
(`train_report.json` + the presence of `prompt_format.json`), evaluation on `<data>_eval.jsonl`
when that file exists, then export to safetensors / gguf / `.wsmc`. On `CUDA out of memory` it
halves the batch and doubles accumulation, keeping the effective batch identical, and retries
once. `logs/` gets one file per stage.

The presets are plain YAML (`configs/presets/*.yaml`) and every flag on the command line
overrides them, so `python3 train.py medium --steps 1200 --lr 1e-4` is the same run with two changes.
Values are deliberately conservative — a run that finishes beats a run that OOMs at hour three.

| preset | model | batch × accum | VRAM | 600 steps |
|---|---|---|---|---|
| `small` | 1.5B | 4 × 8 | ~9 GB | ~1.2 h |
| `medium` | 7B | 2 × 16 + checkpointing | ~22 GB | ~2.5 h |
| `large` | 14B | 1 × 32 + checkpointing | ~23 GB | ~4 h |

### Two knobs that decide whether 7B fits on 24 GB

`--grad-checkpointing` recomputes activations in the backward pass: about 40 % less VRAM for
about 25 % more time, and it is the difference between 7B at seq 512 running and OOMing. It is
on in `medium` and `large` and off in `small` — at 1.5B the memory is not the binding constraint,
so paying the 25 % makes no sense.

`--optim paged_adamw_8bit` keeps optimizer state in 8-bit paged memory instead of fp32 on the
card. For LoRA only the adapters are trainable, so the saving is small but free; `auto` enables
it under qlora on CUDA and leaves plain AdamW everywhere else.

## On a V100 (or any pre-Ampere card)

A V100 is sm70: 16 GB, fp16 tensor cores, **no bf16**, and bitsandbytes' NF4 kernels do not work.
That is not a footnote — it changes three defaults, all handled in code now:

| | Ampere and later | V100 / T4 (sm75) / sm70 |
|---|---|---|
| precision | bf16 autocast | **fp16 autocast** (`torch.cuda.is_bf16_supported()` decides) |
| quantization | 4-bit NF4 QLoRA | **none** — `--mode auto` resolves to `lora` when capability < 7.5 |
| master weights | bf16 | **fp32**, with `GradScaler` — bare fp16 without a scaler underflows |
| eval 4-bit | `--load-in-4bit auto` → on | `auto` → **off** (`run_phase1.py` checks capability) |

If `--mode qlora` is forced on such a card, the load either raises or mis-quantizes; the script
prints the reason and retries as AMP LoRA rather than dying with a bitsandbytes stack trace.

Memory for a 1.5B model at `--max-len 512`, `--batch-size 2`: fp32 weights 6.0 GB, activations
~1.5 GB, logits 0.3 GB, CUDA context ~0.8 GB → **~9 GB of 16 GB**. Batch 4 fits an A100/4090 but
not a 16 GB V100 together with the 151k-vocab logits.

### A 4-hour quota changes the plan, not the loop

Free tiers (AI Studio, Colab) cut the session at 2–4 h regardless of `nohup`. Measure one epoch,
then size `--steps` to fit inside a session:

```bash
# 1) 20-minute smoke on your data and your GPU — before spending quota
python3 training/train_hf_qlora.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --data data/cot_train.jsonl --out /tmp/smoke --mode lora \
    --steps 30 --batch-size 2 --grad-accum 4 --max-len 512 --limit-rows 400

# 2) the real run: ~1 epoch of 20k rows ≈ 600 optimizer steps ≈ 1.2 h on a V100 16 GB
python3 training/train_hf_qlora.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --data data/cot_train.jsonl --out checkpoints/qwen15_cot --mode lora \
    --steps 600 --batch-size 2 --grad-accum 16 --lr 2e-4 --max-len 512 \
    --save-every 100 --probe-rows 8 --probe-every 50 --verify-save

# 3) if the session dies at step 400, continue from the last checkpoint dir
python3 training/train_hf_qlora.py ... --resume-from checkpoints/qwen15_cot/step400
```

`--save-every 100` writes `step100/`, `step200/` … each a peft adapter plus the same
`prompt_format.json`; `--resume-from` loads it through `PeftModel.from_pretrained` (not a
hand-rolled state-dict load, whose key-prefix mismatch is silent). The resumed run gets a fresh
cosine schedule over its own `--steps`, which is a warm restart, not a continuation of the old
schedule — for a 600-step budget the difference is one extra peak-lr segment.

## Why not train a bigger model here?

Hardware. The build host is 2 vCPU / 3 GB with no GPU. A 1B model at 4-bit does not fit in RAM alongside the
framework, let alone train. The reference backbone exists precisely so that "the pipeline works" can be demonstrated
honestly instead of asserted.

## Train from scratch, borrowing nothing

`--from-scratch qwen2` builds a Qwen2-shaped model at random init; `--make-tokenizer N` learns the
BPE vocabulary from `--data`. Together they mean no checkpoint, no downloaded tokenizer and no
teacher model are involved — the corpus and the flag are the whole input.

```bash
python3 training/train_hf_qlora.py --from-scratch qwen2 --make-tokenizer 16384 \
  --hidden 1024 --layers 24 --heads 16 --kv-heads 4 \
  --data data/cot_train.jsonl --out checkpoints/mine-350m --steps 8000
```

Presets encode the sizes that fit each card: `fromscratch-30m` (8 GB), `fromscratch-120m` (16 GB),
`fromscratch-350m` (24 GB), `fromscratch-1b` (24 GB with `--optim adamw8bit`).

Three things that will bite you here:

1. **The tokenizer class must match on both sides.** `make_tokenizer` saves with
   `{"model_type": "qwen2"}`, so `AutoTokenizer` reloads it as `Qwen2Tokenizer`, whose byte-level
   BPE does not produce the same ids as the in-memory `PreTrainedTokenizerFast` that trained it.
   The function therefore reloads through `AutoTokenizer` and returns *that* object, and the
   post-save check catches any future drift.
2. **From-scratch forces full-parameter training.** Low-rank adapters exist to perturb a pretrained
   matrix; on random init there is nothing to perturb. `--mode` is overridden with a printed note.
3. **1B is a multi-day run on one 24 GB card.** 8-bit Adam moments are what make it fit; expect
   3-5 days to a usable loss on an A10, which is why the preset exists to get the shape right
   rather than to finish in a session.

## Which card, which precision

The decision lives in `wuding_smc/hardware.py` and is printed before the first step
(`hardware: device cuda (NVIDIA A10)  sm86  24.0 GB  matmul bfloat16  no scaler  attention sdpa  4-bit ok  tf32 on`).
The tests in `tests/test_hardware.py` pin every row of that table with a fake torch, so CI covers
cards the build host does not have.
