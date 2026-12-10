# Wuding-SMC

[![CI](https://github.com/Maxx-EX/wuding-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/Maxx-EX/wuding-smc/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**SMC (Sequential Monte Carlo) decoding framework for autoregressive LLMs — reference implementation of the
`Wuding-SMC_Formal_Specification` v1.0-final.**

This is not a new transformer architecture. It is the decoding layer the specification describes: a particle-based
decoder that runs `N` trajectories with incremental importance weights, systematic resampling on an ESS trigger,
per-particle KV caches, a rule-based trajectory verifier, and the compute/reporting discipline that makes the results
comparable to greedy / beam / self-consistency.

Three layers ship together:

| Layer | What it is | Status |
|---|---|---|
| `wuding_smc/` | The decoding framework: NQPD (ψ≡1), twisted PRMC hooks (ψ≠1, Phase 2b), verifier, metrics, distortion probe, gates | **157 tests green** |
| `checkpoints/toy_cot.pt` | 0.81M-parameter character-level GPT trained on synthetic arithmetic CoT, so the whole pipeline runs on CPU today | Trained: loss 3.68 → 0.12 |
| `training/train_hf_qlora.py` + `HFBackend` | QLoRA / LoRA / full entry point for a real 1B backbone, plus the adapter the decoder drives it through | **Executed on CPU**: 1.03M Qwen2, 1,600 steps, 23/24 held-out; the 4-bit 1B path still needs your GPU |

> **Read this before you train:** the specification defines how to *decode* a model, not a model. So you get the
> decoder, a real reference backbone small enough to verify on CPU, and a QLoRA path for the 1B model you will train.
> The adapter that connects your trained checkpoint back into the decoder is tested against a genuine
> `transformers` cache — including particle duplication, which is the one thing that silently corrupts SMC.

---

## Training

`train.py` / `run.py` are the real entry points; `train.sh` / `run.sh` are one-line wrappers
that call them, so the bash and Python paths can never drift (AI Studio's hub refuses to host `.sh`).

**Train your own model, borrowing nothing.** `--from-scratch qwen2` with `--make-tokenizer`
learns the vocabulary from your corpus and initialises the weights at random — no checkpoint, no
downloaded tokenizer, no teacher:

```bash
python3 train.py fromscratch-120m --data data/my_corpus.jsonl   # 120M params, 24 GB or 16 GB
python3 train.py --list                                          # every preset, one line each
```

Size presets: `fromscratch-30m` (8 GB), `fromscratch-120m` (16 GB), `fromscratch-350m` (24 GB),
`fromscratch-1b` (24 GB, 8-bit optimizer, multi-day). Any shape is expressible directly:

```bash
python3 training/train_hf_qlora.py --from-scratch qwen2 --make-tokenizer 16384 \
  --hidden 1024 --layers 24 --heads 16 --kv-heads 4 \
  --data data/cot_train.jsonl --out checkpoints/mine --steps 8000
```

**Fine-tune a real backbone instead? One command**

```bash
python3 train.py --list      # small (1.5B) / medium (7B on 24 GB) / large (14B) / cpu
python3 train.py medium      # preflight -> train -> self-check -> evaluate -> export
python3 train.py medium --resume    # after a quota kills the session

python3 scripts/fetch_model.py Qwen/Qwen2.5-7B-Instruct --out models/qwen7b   # modelscope -> hf-mirror
```

### Which card, which precision

`wuding_smc/hardware.py` decides once, from the device, and prints the decision before step 1.
Nothing else in the codebase guesses a dtype.

| card | sm | matmul | scaler | attention | 4-bit | from-scratch ceiling |
|---|---|---|---|---|---|---|
| A100 / A10 / 4090 / 3090 | 8.0+ | bf16 | no | sdpa | yes | 1B (24 GB) |
| T4 / RTX 2080 | 7.5 | fp16 | yes | eager | yes | 350M (16 GB) |
| V100 | 7.0 | fp16 | yes | eager | no | 350M (16 GB) |
| P100 / 1080 Ti | 6.x | fp32 | no | eager | no | 120M |
| Apple MPS | – | fp32 | no | eager | no | 30M |
| CPU | – | fp32 | no | eager | no | the 1M smoke fixture |

fp16 without a scaler underflows to NaN a few hundred steps in; that is why the scaler column is
not optional. bf16 does not need one because its exponent range matches fp32. Volta has the fp16
tensor cores but no NF4 kernels, so `--mode auto` resolves to LoRA there instead of QLoRA — and
says so on stderr rather than failing at load.

Presets are plain YAML in `configs/presets/`; any flag you add overrides them. On
`CUDA out of memory` the script halves the batch and doubles accumulation and retries once,
so the effective batch never changes.

## Quick start

One command, from a fresh clone, on any machine with Python >= 3.10:

```bash
git clone https://github.com/Maxx-EX/wuding-smc && cd wuding-smc
python3 run.py                 # deps -> 157 tests -> demo -> grid -> gates -> package (~2 min)
python3 run.py --quick         # just deps + tests + demo (~30 s)
python3 run.py --full          # also rebuild the 1M CPU training run and score it (~10 min)
python3 run.py --venv          # do it inside ./.venv
```

`run.py` installs only what is missing, writes one log per step to `logs/`, prints a
timed summary, and exits non-zero on the first failure with the failing log tail already
on screen. `--no-install` refuses to touch pip and fails loudly instead.

The same thing step by step:

```bash
cd wuding-smc
python3 -m pip install -r requirements.txt      # torch (CPU), numpy, pyyaml, sympy
make test          # 157 passed (HF adapter tests skip if transformers is absent)
make demo          # one prompt through SMC, printing per-particle weights and diagnostics
make phase1        # baseline grid -> results/phase1_report.md
make gates         # §12.5 gates -> results/gates.md
make verify        # all four in sequence; green exit = release condition
make package       # zip + MANIFEST.sha256 + wheel, verified in a clean-room extract

# optional: the training path itself, on CPU, no download and no GPU
make train-tiny    # tokenizer -> fine-tune a 310k Qwen2 -> merge -> save with prompt_format.json
make eval-tiny     # decode that checkpoint through SMC on a held-out set -> results/phase1_hf.md
```

`make train-tiny` exists so the training chain is not a promise: it builds a small BPE tokenizer over the
synthetic corpus, trains a randomly-initialised Qwen2 (1,028,608 parameters) for 1,600 steps on 2 vCPU, merges the
weights and writes the same `prompt_format.json` a real run writes. `make eval-tiny` then loads that directory with
`--backend hf` and runs the SMC decoder, the verifier and the metrics over it — the same code, one GPU step short.

`make demo` output (trimmed):

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
question   : 'Q: What is 8 - 3?\nA:'
selected trajectory
 Step 1: 8 - 3 = 5
Step 2: the answer is 5
\boxed{5}
extracted answer : '5'
particles
* [2] w=-2.4545 verify=1.000 len= 56 | Step 1: 8 - 3 = 5 ...
  [0] w=-3.6259 verify=-1.000 len= 56 | Step 1: 8 - 3 = 6 ...   <- Family B veto: 8-3=6 is inconsistent
diagnostics
resampling_triggers       : 0
ess_min                   : 6.35
```

---

## The path you will actually take (train → evaluate)

```bash
# 0. install the HF stack (needs a GPU for the 4-bit path)
pip install -r requirements-hf.txt

# 1. build a training file in the format the framework reads
python3 training/train_toy_gpt.py --dump-jsonl data/cot_train.jsonl --examples 20000

# 2. PRE-FLIGHT — never skip this
python3 scripts/check_training_data.py \
    --data data/cot_train.jsonl --model Qwen/Qwen2.5-1.5B-Instruct --max-len 512

# 3. train (writes prompt_format.json next to the adapter)
python3 training/train_hf_qlora.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --data data/cot_train.jsonl --out checkpoints/qwen25_1p5b_cot \
    --steps 3000 --batch-size 4 --grad-accum 8

# 4. evaluate through the exact same decoder, verifier and metrics
python3 scripts/run_phase1.py --backend hf --model-id checkpoints/qwen25_1p5b_cot \
    --dataset gsm8k --limit 200 --seeds 3
```

Step 2 exists because the three failures that waste an afternoon are all silent: a completion with no
`\boxed{}`, a `\boxed{}` that gets truncated away, and a prompt format that differs between training and
evaluation by a chat template. The checker reports which rows, how many, and at what length.

Step 3 records `prompt_format.json` (mode, system message, chat-template hash, fingerprint). Step 4 reads it back
from the checkpoint directory and **refuses to run** on a mismatch — no silent off-distribution evaluation.

On a **V100 / T4 (pre-Ampere)**: no bf16 and no working 4-bit. `--mode auto` resolves to fp32 weights + fp16
autocast + `GradScaler` (a 1.5B model at `max-len 512`, `batch 2` needs ~9 GB of 16 GB), and `--load-in-4bit auto`
stays off. Each `stepN/` checkpoint can be continued with `--resume-from stepN` when a 4-hour quota cuts the
session. Numbers and the sizing table: `docs/TRAINING.md` §"On a V100".

---

## Layout

```
wuding-smc/
├── SPEC.md                     # the specification this implements (verbatim)
├── Makefile                    # test / demo / phase1 / gates / verify / package / train-*
├── wuding_smc/
│   ├── config.py               # ConfigRegistry: 5 configs, revision hashes, run header, drift guard
│   ├── utils.py                # seeding, sampling with log-prob, ESS, Wilson CI, support masking
│   ├── resampling.py           # systematic / multinomial, triggered resampling, weight reset (§2.5)
│   ├── particles.py            # ParticlePool: tokens, lengths, finished flags, log-weights, ψ memory
│   ├── potential.py            # ψ≡1 Identity; rule-relaxation; hidden-consistency; Δψ per particle (§2.3)
│   ├── decoder.py              # SMCDecoder: sample → weight → ESS → resample → reorder
│   ├── router.py               # max-weight / probability-weighted / top-k / weighted fusion
│   ├── diversity.py            # n-gram, hidden-cosine, post-hoc DiversityFilter
│   ├── verifier.py             # §8.4 Family A/B rule verifier + rank_and_select
│   ├── metrics.py              # extraction, pass@k, Wilson CI, bootstrap CI, compute matching, vote sanity
│   ├── diagnostics.py          # StepRecord/Diagnostics, Gate 1 machine dynamics, streaming divergence
│   ├── distortion.py           # §8.3 distortion probe and gate (symmetric KL)
│   ├── context.py              # sliding-window dialogue context, chat-template fingerprint (§9.2)
│   ├── prompting.py            # prompt contract: mode + system + template hash, saved with the adapter
│   ├── backends/
│   │   ├── table.py            # exact-distribution oracle (3-token Markov), used for statistical truth
│   │   ├── toy_gpt.py          # trainable CPU reference backbone
│   │   └── hf.py               # transformers adapter: 4-bit load, cache reorder/truncate, O(1) clone
│   ├── data/synthetic_cot.py   # deterministic arithmetic CoT corpus
│   └── eval/                   # datasets, harness, results table
├── configs/                    # decoding / verifier / seeds / mmlu_stem / distortion_probe (1000 items)
├── training/
│   ├── train_toy_gpt.py        # trains checkpoints/toy_cot.pt on CPU in ~140 s (+ --dump-jsonl)
│   └── train_hf_qlora.py       # QLoRA for Qwen2.5-1.5B / Llama-3.2-1B (not run here)
├── scripts/
│   ├── make_probe_set.py       # regenerates the 1000-item distortion probe
│   ├── check_training_data.py  # pre-flight: \boxed{}, extraction round-trip, truncation, template
│   ├── smoke_demo.py           # one-prompt end-to-end with diagnostics
│   ├── run_phase1.py           # baseline grid; --dataset fixture|gsm8k|math500|humaneval|jsonl
│   ├── run_gates.py            # §12.5 gate evaluation
│   └── run_all.sh              # test → demo → phase1 → gates
├── tests/                      # 157 tests, 15 files
├── checkpoints/                # toy_cot.pt + tokenizer + meta
├── results/                    # generated: phase1_report.md, phase1.json, gates.md
└── docs/                       # COMPLIANCE / TRAINING / TEST_REPORT
```

---

## What the decoder does per step

```python
tokens, logp = sample_with_logprob(logits, temperature, top_k, top_p)   # §2.4 FP32 logprob
delta = delta_log_psi(psi_t(particles), psi_prev, clip)                 # §2.3 per particle
log_w = log_w + logp + delta                                            # §2.1
ess = ess_from_logw(log_w)                                              # FP32
if ess < tau * N and not last_step:
    order = systematic_resample(log_w, generator)                       # §2.5
    pool.reorder(order); backend.reorder(order); psi.on_resample(order)
    log_w = reset_log_weights(N)                                        # w <- 1/N
```

Three invariants the tests pin down, because each silently corrupts the distribution when broken:

1. **Resampling reorders everything that carries particle identity** — the tokens sampled this step, hidden states,
   `finished`, `lengths`, the KV cache, and the potential's per-particle memory. Reordering only the cache feeds
   particle A's token into particle B's context. On the HF adapter this is verified against a real `DynamicCache`,
   including the duplication case (`order=[0,0,0,0]`).
2. **Log-weights accumulate in FP32**, never FP16, and reset to exactly `-log N` after resampling.
3. **Δψ is per particle** (§2.3). A global scalar ψ moves every weight together — indistinguishable from a
   temperature change.

### Where the inner loop spends its time, and what was cut (v1.6.1)

The per-step bookkeeping, not the forward pass, is what limits particle count on a small GPU: at N=64 a full
sentence was dominated by host-side Python rather than by `model.forward`. Four changes, all behaviour-preserving:

| | before | after |
|---|---|---|
| softmax for resampling + softmax for `max_weight` | 2 per step | 1, reused |
| ESS | `exp(2·lse(log w) − lse(2·log w))` | `1 / Σ w²` on the same normalised weights |
| distinct-prefix count | rebuild `(N, t)` matrix, hash every row | incrementally maintained `bytes` prefixes, permuted by `order` |
| `weighted_fusion` | per particle per round `seqs[i][:pos] == fused` → O(N·T²) | `alive` invariant, O(N·T) |

Measured on the CPU table backend (pure bookkeeping, no model in the loop), 128 steps, best of 3:

```
N=  8   0.229 → 0.200 ms/step   +12.7%
N= 32   0.282 → 0.211 ms/step   +25.5%
N= 64   0.369 → 0.230 ms/step   +37.5%
```

The gain grows with N because the cost that was removed scaled with N·T. `1/Σw²` was checked against the
log-sum-exp form on 300 random weight vectors: max relative difference 2.6e-6, and it cannot overflow the way
`exp(2·lse)` does. `tests/test_decoder_opt.py` pins the two things that are easy to get wrong — the streaming
token recorded under a resample, and the fused-prefix vote against the old O(N·T²) reference.

**One real bug fixed on the way.** The token appended to `stream_tokens` was read as `tokens[argmax(log w)]`
*after* `index_select(order)` had already permuted `tokens`, so a resample step recorded a different particle's
token into the §4.2 divergence statistics. It is now captured before reordering; the regression test fails with
`assert 2 == 3` if that capture is moved back.

---

## Configuration and reproducibility

Every table carries the five config hashes in its header:

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
```

- Hashes are `sha256(file)[:12]`; the drift guard refuses to run if a config's declared `version` stops matching its
  content hash.
- `seeds.yaml` declares 8 production seeds and a `reduced` set of 3; the reduced set is what `make phase1` uses, and
  the table says `N=3`.
- `decoding.yaml` pins `ess_threshold_tau: 0.5`, `post_resample_reset: uniform`, temperature, `L_max`, `N`,
  top-k/p, and the weight semantics below.

### The one place the spec is internally inconsistent

§2.1 writes `w_t ∝ w_{t-1} · p(x_t | x_{<t})`. With an ancestral proposal `q = p` the correct incremental weight for
an unbiased target is `p/q = 1`; literally multiplying by `p` makes the weighted measure proportional to `p²` — a
different, sharper target. `configs/decoding.yaml` exposes the choice instead of quietly picking one:

```yaml
weights:
  mode: likelihood        # likelihood | ratio
  proposal: model         # model | uniform_support
```

- `likelihood` + `model` — literal §2.1 behaviour; measure ∝ `p²`. Default, so spec numbers reproduce exactly.
- `uniform_support` + `ratio` — statistically correct NQPD; measure exactly `p`. Pinned by three empirical tests
  against an enumerable oracle (see `docs/COMPLIANCE.md` §1).

---

## Results on the synthetic fixture (harness self-test, not a benchmark)

24 items × 3 seeds × `N=8`, `L_max=64`, verifier attached; `results/phase1_report.md`:

| method | pass@1 selected | pass@1 vote | vote 95% CI (bootstrap) | fwd tokens |
|---|---|---|---|---|
| smc | 100.00 ± 0.00 | 75.00 ± 11.02 | [65.3, 84.7] | 607 |
| sc | 79.17 ± 7.22 | 79.17 ± 7.22 | [69.4, 88.9] | 608 |
| greedy | 87.50 ± 0.00 | 87.50 ± 0.00 | [79.2, 94.4] | 76 |
| beam | 83.33 ± 0.00 | 83.33 ± 0.00 | [75.0, 91.7] | 643 |
| n1 | 69.44 ± 8.67 | 69.44 ± 8.67 | [58.3, 79.2] | 76 |

What that says, without spinning it:

- **SMC-vote does not beat self-consistency** (75.0% vs 79.2%, budget matched at 0.13%, bootstrap CIs overlapping).
  At this scale Gate 2 is NO-GO — the negative result the spec anticipates.
- **The 100% column belongs to the verifier**: Family B hard-vetoes any trajectory whose own arithmetic is
  inconsistent, so a fluent wrong chain cannot win. That is §8.4, not SMC.
- **Gate 1 fails at production temperature** and passes at `T=2.5` — explained in `results/gates.md`; it is a
  property of an 0.81M model whose particles barely diverge, not of the implementation.

### The trained CPU backbone, scored end to end

`checkpoints/tiny_hf_cpu` is a 1,028,608-parameter Qwen2 trained here (1,600 steps, ~6 min on 2 vCPU),
evaluated on 24 held-out rows it never saw; `results/phase1_hf.md`:

| method | pass@1 selected | pass@1 vote | fwd tokens |
|---|---|---|---|
| smc | 100.00 | 95.83 | 1125 |
| sc | 91.67 | 91.67 | 1125 |
| greedy | 95.83 | 95.83 | 141 |
| beam | 95.83 | 95.83 | 1180 |
| n1 | 66.67 | 66.67 | 141 |

Read it as a **chain test, not a capability result**: the task is one template with unseen operands, so 96 %
means tokenizer, prompt contract, training loop, save, reload and incremental decode all agree — a broken link
anywhere produces text of the wrong shape, which is exactly what the earlier failures looked like. Gate 1 still
fails (particles of a 1M model do not diverge), and SMC-vote still does not beat SC.

Two traps this run exposed are written down in `docs/TRAINING.md` §"Five things that will bite you": the
tokenizer *class* drift, and `transformers.generate()` without an `attention_mask` returning a different answer
than prefill-plus-step on identical weights (8 % vs 96 % on the same checkpoint).

---

## Model formats

```bash
python3 scripts/export_model.py --model checkpoints/tiny_hf_cpu --out dist --format all
```

| format | file | what it is | verified how |
|---|---|---|---|
| HF directory | `checkpoints/<name>/` | `config.json` + safetensors + tokenizer + `prompt_format.json` | this is what training writes and what `--backend hf` loads |
| safetensors | `<name>.safetensors` | one merged weight file; a QLoRA adapter is merged in first | reloaded and compared tensor-by-tensor |
| gguf | `<name>.gguf` | llama.cpp container, Qwen2 tensor names, BPE tokens + merges + chat template, F32 | re-opened, metadata and a probe tensor compared |
| **`.wsmc`** | `<name>.wsmc` | this project's bundle: weights + config + tokenizer + prompt fingerprint in one hash-verified file | manifest re-hashed member by member |

`.wsmc` is the format that carries the one thing the others lose: the **prompt contract**. A plain
`.safetensors` file knows nothing about how text was turned into tokens, which is exactly the gap that lets a
checkpoint train on chat-formatted prompts and get evaluated on raw ones. A bundle either verifies and describes
itself, or refuses to load.

```python
from wuding_smc.bundle import verify_bundle, extract_bundle
print(verify_bundle("dist/tiny_hf_cpu.wsmc").prompt_fingerprint)   # hash-checked, no weights written
path = extract_bundle("dist/tiny_hf_cpu.wsmc")                     # -> temp dir for HFBackend
```

## Non-goals

- **No CUDA kernels.** §10.2 triggers are not met (`N ≤ 16`, batch 1, no CUDA-graph requirement). Gate 4 is NO-GO.
- **No lazy KV copy.** Gated behind the §6.2 trigger (≥7B, ctx ≥2048, or N ≥32).
- **No benchmark numbers.** Loaders for GSM8K / MATH-500 / HumanEval / MMLU-STEM exist, nothing was downloaded here.
  Every fixture row is stamped `source: synthetic_cot`.
- **No Phase 2b result.** ψ≠1 is implemented and gated; Gate 2 is NO-GO, so Phase 2b is not entered.

---

## Reference

## License

MIT — see [LICENSE](LICENSE). The specification text in `SPEC.md` is included so the implementation can be read
against it; the code is what this repository licenses.

## Citing

```bibtex
@software{wuding_smc_2026,
  title  = {Wuding-SMC: sequential Monte Carlo decoding for autoregressive LLMs},
  author = {Wu Ding Studio / Null Sector},
  year   = {2026},
  url    = {https://github.com/Maxx-EX/wuding-smc}
}
```

---

Wu Ding Studio / Null Sector · implementation of `Wuding-SMC_Formal_Specification` v1.0-final.
Test evidence: `docs/TEST_REPORT.md`. Spec deviations and justifications: `docs/COMPLIANCE.md`.
Training handoff: `docs/TRAINING.md`.