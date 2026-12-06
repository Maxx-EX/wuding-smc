# Test report

Produced on the build host: Linux, 2 vCPU, 3 GB RAM, no GPU. Python 3.12, torch 2.15.0+cpu, numpy 1.26.4,
sympy 1.14.0, pyyaml 6.0, pytest 9.2.0, transformers 5.26.0 (installed only to exercise the HF adapter on a
randomly-initialised tiny Qwen2 — no weights downloaded).

---

## 1. Suite result

```
$ python3 -m pytest tests -q
157 passed in 20.4s
```

JUnit cross-check: `tests=157, failures=0, errors=0, skipped=0`.

| file | tests | what it locks down |
|---|---:|---|
| `test_config.py` | 18 | config hashes, run header, drift detection, FP16 weight rejection, Phase 2b gate, 18 MMLU subjects, 1000 probe rows, KV formula, lazy-copy threshold |
| `test_resampling.py` | 11 | systematic vs multinomial variance, moment unbiasedness, ESS endpoints and shift invariance, `N=1` never triggers, FP32 weight reset |
| `test_potential.py` | 9 | the three statistical ground-truth tests, per-particle Δψ, clipping, `pool.reorder` carrying ψ memory, Phase gating |
| `test_sampling.py` | 10 | top-k / top-p / full support, support containment, FP32 log-prob vs hand computation, temperature, uniform proposal `log q = -log k` |
| `test_decoder.py` | 14 | `N=1` degeneration, shapes, post-resample normalization, trigger only on downward ESS crossing, streaming divergence, `output_lock` divergence = 0, router modes, post-hoc filter, Gate 1 pass/reject |
| `test_baselines.py` | 8 | greedy determinism and argmax equality, EOS stop, beam determinism/width, beam score ≥ greedy, independent SC samples, seeded `sample_once`, ancestral `N=1` |
| `test_verifier.py` | 14 | Family A weights, Family B veto, statement-boundary numeric runs, symbolic lines not vetoed, rank-and-select |
| `test_metrics.py` | 15 | extraction, pass@k, Wilson/combined CI, **bootstrap CI**, compute matching, vote sanity check |
| `test_context.py` | 7 | budget enforcement, sliding-window eviction, template fingerprint mismatch raises, state round-trip |
| `test_toy_model.py` | 8 | incremental step ≡ full recompute, reorder duplication, truncate, KV byte scaling, save/load, loss drop over 13 steps |
| `test_distortion.py` | 9 | identity KL ≈ 0, twist KL > 0, β monotonicity, gate verdicts, ψ=1 column rule |
| `test_end_to_end.py` | 6 | trained checkpoint answers `8 - 3`, harness over 4 methods, verifier scores attached, Gate 1 structure, SMC costs > 2× greedy, fixture determinism |
| `test_hf_backend.py` | 13 | **real `transformers` cache**: prefill/step equivalence, particle duplication and permutation, truncate, KV bytes vs analytic formula, O(1) clone, unsupported-cache error, full `SMCDecoder` run, greedy **step ≡ `generate(attention_mask=…)`** |
| `test_prompting.py` | 11 | chat/raw encoding, `BatchEncoding` normalisation, fingerprint stability and sensitivity, save/load, edited-file detection |
| `test_bundle.py` | 4 | `.wsmc` round-trip preserves weights and prompt fingerprint, corrupted member rejected by hash, missing prompt contract refused at export, unlisted member rejected |

Without `transformers` installed, `test_hf_backend.py` skips and the suite reports **140 passed, 13 skipped** (a core
install additionally skips the 4 bundle tests if `safetensors` is absent) — the
framework itself has no HF dependency.

---

## 2. The three tests that decide whether the weighting is right

The decoder's empirical weighted distribution is compared against a 3-token Markov oracle whose distribution is
enumerable, so "unbiased" is measured rather than asserted.

| test | claim | measured |
|---|---|---|
| `test_nqpd_matches_the_exact_model_distribution` | `ratio` + `uniform_support` ⇒ weighted measure equals `p` | max deviation **< 0.03** |
| `test_twisted_target_is_p_times_psi_T_not_a_product_of_all_potentials` | twisted target is `p·ψ_T`; forgetting the `ψ_{t-1}` denominator diverges | correct TV **0.025** vs **>3×** worse |
| `test_default_profile_weighted_measure_is_the_declared_p_squared_tilt` | literal §2.1 profile targets `p²` | matches `p²` within 0.03, **TV vs p > 0.15** |

The third is the honest one: the spec's written update, taken literally with `q = p`, is a sharpened target.
`docs/COMPLIANCE.md` §1 explains both profiles and which one to use for unbiasedness claims.

---

## 3. HF adapter verification (new in v1.1)

The adapter is the only component that must survive a real `transformers` cache object, and its failure mode is
silent: after resampling every particle keeps its own weights but reads someone else's context — the run looks fine
and the distribution is wrong. All 12 tests compare against **full recomputation**, the only available ground truth:

- `prefill` logits ≡ a plain forward pass;
- cached `step` ≡ recomputing the whole prefix (`atol 1e-5`);
- `reorder([0,0,0,0])` produces four rows bit-identical to a single-particle reference — i.e. duplication works;
- a permutation `[1,0]` moves state, not just the batch order;
- `truncate` shortens the cache and subsequent steps still work;
- `kv_bytes` scales exactly 4× for 4 particles and lands within 5% of the analytic
  `layers × 2 × batch × kv_heads × head_dim × seq × elem_size`;
- `clone()` is O(1) (same weights object, empty cache) — this is what makes `run_phase1 --backend hf` affordable
  instead of reloading a 1B model per method;
- an unsupported cache type raises with an instruction rather than silently aliasing;
- the **full `SMCDecoder` loop** runs over the real cache with weights that sum to 1.

Three `transformers` 5.x incompatibilities were found and fixed while doing this (documented in `docs/COMPLIANCE.md`
§14): `cache=` replaces `past_key_values=`, `dtype=` replaces `torch_dtype=`, `DynamicCache.crop()` now takes a
negative token count rather than a max length, and layer state moved from `key_cache` to `layers[i].keys`.

---

## 4. The prompt-contract bug this suite caught

`PromptFormat.encode` originally did:

```python
ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors=None)
return list(ids)
```

On `transformers` ≥ 5 that call returns a `BatchEncoding`, which subclasses `UserDict` — **not** `dict`. So
`list(ids)` yielded the *keys*, `["input_ids", "attention_mask"]`, and the encoder returned two token ids for every
prompt. Training would have consumed 2-token prompts while evaluation consumed real ones; nothing would have
raised, and the loss would have looked plausible.

The fix asks for `tokenize=True, return_dict=False` first, then normalises `Mapping`/`Tensor`/nested-list returns.
`test_batch_encoding_return_value_is_normalised` pins it. This is exactly the class of failure that
`scripts/check_training_data.py` now catches before a GPU run.

---

## 5. Phase 1 reduced grid (harness self-test)

`make phase1` — 24 synthetic fixture items (`+ -`), 3 reduced seeds, `N=8`, `L_max=64`, temperature 1.0, verifier
attached. Output: `results/phase1_report.md`.

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
seeds: N=3  temperature=1.0  L_max=64  N_particles=8
```

| method | pass@1 % selected | pass@1 % vote | vote 95% CI (bootstrap, 72 items) | fwd tokens mean |
|---|---|---|---|---|
| smc | 100.00 ± 0.00 | 75.00 ± 11.02 | [65.28, 84.72] | 607 |
| sc | 79.17 ± 7.22 | 79.17 ± 7.22 | [69.44, 88.89] | 608 |
| greedy | 87.50 ± 0.00 | 87.50 ± 0.00 | [79.17, 94.44] | 76 |
| beam | 83.33 ± 0.00 | 83.33 ± 0.00 | [75.00, 91.67] | 643 |
| n1 | 69.44 ± 8.67 | 69.44 ± 8.67 | [58.33, 79.17] | 76 |

Four observations, none flattering and all real:

1. **SMC-vote (75.0%) does not beat self-consistency (79.2%)** at a matched budget (607 vs 608 tokens, 0.13% apart),
   and the bootstrap CIs overlap almost completely. The §5.6 combined-CI sanity check passes, so this is a result,
   not a bug: at 0.81M parameters SMC pruning buys nothing.
2. **The 100% "selected" column is the verifier's.** Family B hard-vetoes any trajectory whose own arithmetic is
   inconsistent (`8 - 3 = 6` → −1.0), so a fluent wrong chain cannot win rank-and-select. That belongs to §8.4, and
   attributing it to SMC would be the aggregation error §5.4 warns about.
3. **Greedy (87.5%) beats NQPD-vote (75%).** With a near-deterministic tiny model, sampling noise costs accuracy that
   voting cannot recover — which is also why Gate 1 has nothing to resample at production temperature.
4. **Seed std is 0 for deterministic methods and huge for sampled ones (±11 pp).** That is not a bug either: the
   ±0 is "no seed sensitivity", and the bootstrap CI is the interval that matters at 24 items.

Numbers on this fixture are **not** benchmark results: every row is stamped `source: synthetic_cot`, the status is
`internal`, and the footer repeats it.

---

## 6. §12.5 gates (`results/gates.md`)

| gate | verdict |
|---|---|
| 1 — harness works | **CONDITIONAL PASS**: 0/72 production runs satisfy machine dynamics at T=1.0 (min ESS 4.46/8, never below 4.0); at T=2.5, 6/6 prompts pass (trigger rate 0.10–0.16, ESS dips to ~1.1–2.1 and recovers) |
| 2 — SMC worth it | **NO-GO**: SMC-vote 75.0% vs SC 79.2% at matched budget, bootstrap CIs overlapping — the anticipated negative result, recorded rather than hidden |
| 3 — potential defensible | identity probe KL ≈ 7e-8 (sanity), rule probe KL ≈ 1.5e-7; token-level distortion is negligible on this backbone because the rule score is constant along the path and the marker step is already a point mass |
| 4 — port justified | **NO-GO**: no §10.2 trigger (N ≤ 16, batch 1, no CUDA-graph requirement) → stay in Python |

Why Gate 1 fails and why that is not an indictment of the code: both criteria describe a *population*. An 0.81M
character model produces near-identical particles, so its weights barely spread — ESS bottoms out at 4.5–8 of 8 and
resampling never fires. Raise the sampling temperature and the particles genuinely diverge; the same code then
satisfies both criteria on every prompt tested. A real 1B model, where particles take different reasoning routes
after the first few tokens, is the regime these criteria were written for.

---

## 7. What is *not* covered

| area | status |
|---|---|
| End-to-end QLoRA training on a real 1B model | not executed: no GPU, no `bitsandbytes`. Script compiles and shares the verified data/target path |
| Real checkpoint loaded through `HFBackend` (weights from disk) | not executed: no weights on this host. The adapter's *mechanics* are verified on a tiny random Qwen2 |
| GSM8K / MATH-500 / HumanEval / MMLU-STEM numbers | not measured; loaders and `--dataset` plumbing exist, nothing downloaded |
| CUDA kernels, lazy KV copy | deliberately absent (§10.2 / §6.2 triggers not met) |
| Long-session streaming stress | `DialogueContext` and `output_lock` unit-tested; no hour-long session test |
| Phase 2b (ψ ≠ 1) end-to-end | gated and unit-tested, not entered — Gate 2 is NO-GO |

---

## 8. Reproducing this report

```bash
make verify        # tests -> demo -> phase1 -> gates, stops on first failure
```

or step by step:

```bash
python3 -m pytest tests -q
python3 scripts/run_phase1.py --items 24 --seeds 3
python3 scripts/run_gates.py
```

Determinism: `set_seed()` seeds `random`/`numpy`/`torch` and returns a `torch.Generator`; the harness derives a
per-(seed, method) generator, so the table reproduces on the same stack. The fixture is generated from `seed=7` and
is byte-identical across runs. The bootstrap uses its own seed (0) and is documented in `metrics.bootstrap_ci`.