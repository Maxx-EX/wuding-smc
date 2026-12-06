# Compliance notes — where this implementation follows the spec, and where it deliberately differs

Everything below is a *decision*, not an accident. Each item names the section it touches, what the spec says, what
the code does, and how to get the other behaviour back.

---

## 1. §2.1 incremental weight: the spec's formula and the `p²` target

**Spec.** `w_t ∝ w_{t-1} · p(x_t | x_{<t})`, with the baseline described as "unbiased ancestral SMC" (NQPD).

**Tension.** For ancestral sampling the proposal is the model itself, `q = p`, so the importance weight of a
trajectory is `p/q = 1`. Multiplying by `p` at every step instead accumulates `∏ p(x_t)` — the weighted empirical
measure converges to `p²`, not `p`. `p²` is a legitimate *sharpened* target, but it is not the unbiased target the
same section claims, and it changes what pass@1 means.

**What the code does.** Both are available, and the choice is data, not a code fork:

```yaml
# configs/decoding.yaml
weights:
  mode: likelihood        # likelihood (literal §2.1) | ratio (p/q)
  proposal: model         # model (q = p) | uniform_support (q = uniform over retained support)
```

| `mode` + `proposal` | Weight per step | Target measure | Use |
|---|---|---|---|
| `likelihood` + `model` | `p(x_t)` | `p²` | default: reproduces §2.1 verbatim |
| `ratio` + `uniform_support` | `p(x_t) / (1/k)` | `p` | statistically correct NQPD |

**How it is pinned.** Three tests in `tests/test_potential.py` measure the empirical weighted distribution against
the exact distribution of a 3-token Markov oracle (`TableBackend`), which is enumerable, so "unbiased" is a
measurable claim rather than an assertion:

- unbiased config → max deviation from `p` < 0.03;
- twisted config → weighted measure matches `p · ψ_T`, while a naive implementation that forgets the `ψ_{t-1}`
  denominator diverges with TV > 3× larger;
- default config → matches `p²` (max deviation < 0.03) **and** TV against `p` > 0.15.

That third result is the reason this note exists: if you report numbers from the default config, say "sharpened
target `p²`", not "unbiased NQPD".

**Recommendation.** Use `ratio` + `uniform_support` for any claim about unbiasedness, pass@k, or comparison with
self-consistency. The default stays literal so that a reader reproducing §2.1 gets §2.1.

---

## 2. §2.3 Δψ must be per particle

`delta_log_psi()` operates on a `[N]` tensor and the decoder keeps each particle's previous `ψ` value in
`ParticlePool.psi_log`. After resampling, `pool.reorder(order)` carries that memory along with the tokens; a global
scalar ψ would make every weight move identically and would be indistinguishable from a temperature change.

`tests/test_potential.py` checks the per-particle path directly (`Δψ_i ≠ Δψ_j` for particles with different
prefixes), plus the clipping path and the phase gate.

---

## 3. §2.4 FP16 forward, FP32 weights

- Forward passes run in the backend's dtype (FP16 on GPU, FP32 on CPU).
- Log-probabilities are recomputed in FP32 from the retained support: `sample_with_logprob` casts logits to FP32
  before `log_softmax`, so the accumulated weight never sees an FP16 `log p`.
- `reset_log_weights(N)` writes exactly `-log N` in FP32 after every resampling.
- A config that asks for FP16 log-weight accumulation is rejected at load time (`ConfigRegistry` raises), because
  the failure it causes is silent: weights flatten, ESS stays high, resampling never fires.

---

## 4. §2.5 systematic resampling and the trigger

`wuding_smc/resampling.py` implements systematic resampling (single uniform draw, evenly spaced pointers) and
multinomial as the reference. Resampling fires only when `ESS < τ·N` **and** it is not the last step, then weights
are reset to uniform.

Why systematic rather than multinomial: lower variance for the same `O(N)`. `tests/test_resampling.py` checks that
its empirical variance is below multinomial's on a fixed weight vector, that first and second moments are unbiased,
that `N=1` never triggers, and that the post-resample weights are exactly `1/N` in FP32.

One subtlety the test suite forces you to get right: after resampling, **the tokens sampled in the current step must
be reordered too**, not just the KV cache. Missing that was a real bug in this implementation (TV 0.34 against the
oracle) and is now covered by `tests/test_decoder.py::test_reorder_moves_sampled_tokens`.

---

## 5. §3 diversity — three separate mechanisms, not one knob

| Mechanism | Where | What it prevents |
|---|---|---|
| Post-hoc filter (`DiversityFilter`) | `diversity.py` | near-duplicate outputs in pass@k |
| Router (`router.py`) | between particles and output | max-weight vs probability-weighted vs top-k fusion |
| Streaming `output_lock` | `decoder.py` | the committed prefix drifting away from the reported one |

`streaming_divergence()` in `diagnostics.py` scores how far later tokens disagree with the locked prefix; with
`output_lock` enabled it returns exactly 0 by construction, which is the point — divergence is a property of the
*unlocked* streaming mode and must be reported, not hidden.

---

## 6. §5 compute matching

`compute_match()` compares configuration **means** of forward tokens with ±10%. The harness reports raw counts per
method and the match verdict in the footer. In the shipped run, SMC (607) vs self-consistency (608) matches at
0.13%; SMC vs greedy (76) does not, and the table says so. Greedy and beam are reported as lower-budget reference
points, never as compute-matched baselines.

---

## 7. §5.6 vote sanity check

NQPD particles become correlated after resampling, so NQPD-vote accuracy carries larger variance than
self-consistency's independent-sample vote. The spec's criterion is that the gap lies inside the **combined 95% CI**,
not that the two are equal. `sanity_check_vote_agreement()` implements exactly that and names the three usual
implementation suspects when it fails. The Phase 1 run passes it (75.0% vs 79.2%).

---

## 8. §6 KV cache accounting

`ToyGPTBackend.kv_bytes()` and `HFBackend.kv_bytes()` both report real tensor bytes. The config-level estimate for
the §7.1 target (Qwen2.5-1.5B, ctx 512, N=8) is 14.7 MB, and `tests/test_config.py` pins the formula at
14.7 / 16.8 / 268 MB for N = 8 / 16 / 64 — so a change in head count or layer count that silently changes memory
assumptions gets caught.

Lazy KV copy is **not** implemented: at this scale full duplication is cheap and the lazy path is gated behind the
§6.2 trigger (≥7B, ctx ≥2048, or N ≥32).

---

## 9. §8.3 distortion gate

`run_distortion_probe()` walks the model's own decoding path and measures per-step divergence between `p` and the
ψ-twisted distribution over the retained top-k support.

Two deliberate choices:

1. **Symmetric KL.** One-sided `KL(p‖q)` is blind when `p` is degenerate: if the base distribution is a point mass,
   the divergence is 0 no matter where the twist moves mass. The probe reports `max(KL(p‖q), KL(q‖p))`, and the
   loaded model shows exactly this pathology at the `\boxed{}` closing step.
2. **The probe measures token-level distortion only.** A rule potential can leave every token distribution untouched
   (because the rule score is constant on the path) while still acting as a sequence-level acceptance filter. The
   gate's verdict must be read together with that caveat, which `results/gates.md` states explicitly.

---

## 10. §8.4 verifier

Family A gives a weighted score over format properties with weights 0.2 / 0.2 / 0.4 / 0.2; Family B is a hard veto —
any internally inconsistent equation sends the trajectory to `veto_floor` (-1.0) regardless of Family A.

The numeric extractor only accepts a numeric run at a **statement boundary** and rejects runs whose preceding
statement fragment contains letters. Without that rule, `x + 2 = 5` was read as `2 = 5` and every symbolic solution
was vetoed — a false veto is worse than a missed one, because it silently deletes correct trajectories.

---

## 11. §9.2 chat template fingerprint

`DialogueContext.save()` stores the template fingerprint; `load()` raises on mismatch. Training/inference template
drift is otherwise invisible until the numbers are wrong for unexplained reasons.

---

## 12. §10.2 — no CUDA port

Trigger conditions: >35 ms/token on a 4090, N>16, batch>1, or CUDA-graph requirements. None hold for the shipped
configuration (N ≤ 16, batch 1, no graph capture). Gate 4 is NO-GO, and `results/gates.md` records the reasoning
instead of shipping speculative kernels.

---

## 13. Prompt contract (addition, not in the spec)

The spec pins the chat template's fingerprint for dialogue state (§9.2) but says nothing about the prompt boundary
between training and evaluation — which is where a decoding framework actually loses its numbers. `wuding_smc/prompting.py`
records `mode` (chat/raw), the system message, the tokenizer's chat-template hash, and a fingerprint; the training
script writes `prompt_format.json` next to the adapter and the evaluation script reads it back and refuses to run on a
mismatch.

Why this is not over-engineering: with `transformers` ≥ 5, `apply_chat_template(..., return_tensors=None)` returns a
`BatchEncoding`, whose `list()` yields the *keys* — a two-token prompt, silently. That bug was live in this package
until the prompt-contract tests caught it (`docs/TEST_REPORT.md` §4). The lesson generalises: every boundary that
converts text to ids needs an assertion.

## 14. HF adapter portability (`transformers` 4.x → 5.x)

Verified against 5.26 on CPU, with fallbacks kept for 4.36–4.44:

| change | what the adapter does |
|---|---|
| `cache=` replaces `past_key_values=` | passes `cache=`, falls back on `TypeError` |
| `dtype=` replaces `torch_dtype=` | same fallback pattern |
| `DynamicCache.crop(n)` now means "remove n tokens" | tries max-length semantics, then negative-count semantics, then slices `layers[i].keys` directly |
| `key_cache`/`value_cache` → `layers[i].keys`/`.values` | `reorder`, `truncate`, `kv_bytes` all handle both |
| `batch_select_indices` may be absent | falls back to `index_select(0, idx)` per layer, which supports duplication |

`clone()` returns a new backend over the *same* weights with an empty cache (O(1)). Without it, `run_phase1
--backend hf` would reload a 1B checkpoint once per method per seed.

## 15. Statistics added for real runs

`metrics.bootstrap_ci` provides a percentile bootstrap over items (2000 resamples, seeded). Seed-to-seed ± answers
"does this reproduce?"; the bootstrap answers "how much of this number is item sampling?" — at 200 GSM8K items the
second question dominates. Gate 2 now refuses to call a positive gain real while the two bootstrap CIs overlap,
which is stricter than the spec's 1-std rule and cheap to satisfy at scale.

## 16. Training script decisions worth knowing

Beyond the spec (which is a decoding spec), three choices in `training/train_hf_qlora.py`:

**Three modes, one loop.** `--mode qlora|lora|full` differ only in how the base model is loaded; the data path,
prompt contract, probe evaluation and save format are identical, so a CPU `full` run exercises the same code a GPU
`qlora` run will. `auto` picks `qlora` only when CUDA *and* `bitsandbytes` are both present.

**Merge before saving.** After training, LoRA weights are merged into the base and the result is written as a plain
causal LM. Evaluation therefore loads with `AutoModelForCausalLM` and cannot silently pair an adapter with the wrong
base. The separate-adapter layout is still available (`--no-merge`), but then the checkpoint is not directly
decodable.

**A fixed probe batch, scored every 100 steps.** Training-batch loss is a moving average over freshly sampled
minibatches; it can fall while the model learns nothing generatively. The probe batch is not resampled, so its curve
is comparable across steps. This was added after an actual failure: a run reached 0.003 on training batches and 8.3
on the same data after reload — the model had learned one token of the template and nothing else.

## 17. Packaging (`scripts/package.sh` / `make package`)

`zip -r` of a working tree ships whatever happens to be there — caches, logs, a half-written report. The packaging
script instead tests, stages a filtered copy, writes `MANIFEST.sha256`, optionally builds a wheel, and then
**extracts the archive into a temp directory and runs the suite again**. If the archive is missing a file that the
working tree had (a data file, a template, a checkpoint), the clean-room run fails and nothing is delivered. The
release therefore asserts "this zip is complete", not "this directory works".

## 18. Not implemented (and why)

| Spec item | Status | Reason |
|---|---|---|
| Lazy KV copy / memory pool (§6.2) | stubbed | trigger not reached at ≤1B / ctx 512 / N ≤ 16 |
| Custom BPE tokenizer (§10) | not implemented | only needed for a bespoke base model; the reference backbone is char-level by design |
| Phase 2b results | not entered | Gate 2 is NO-GO at this scale (see `results/gates.md`) |
| Learned trajectory evaluator (Phase 3) | not implemented | out of scope for a decoding framework delivery |
| CUDA kernels | not implemented | no §10.2 trigger |

## 19. Two evaluation traps found on the last pass

**`generate()` is a second decoder, and on `transformers` 5.26 it needs a mask.** A one-row
`model.generate(input_ids)` call without `attention_mask` returned a different continuation than
`HFBackend.prefill` + `step` on identical weights: `Qwen2ForCausalLM` answered `4 - 2` as `5` instead of `2`, and an
eval sweep built on it reported 8 % where the framework reported 95.8 % on the same checkpoint. Passing
`attention_mask=torch.ones_like(input_ids)` makes the two agree. The framework never calls `generate()`; the
equivalence is now pinned by `tests/test_hf_backend.py::test_incremental_decode_matches_generate_with_an_attention_mask`
so the adapter cannot silently drift into the unmasked path, and the trap is documented in `docs/TRAINING.md`.

**The report's dataset label had two sources.** `run_phase1.py` wrote `dataset_label` into the table footer but
hard-coded `"synthetic_cot fixture (+,-)"` into the JSON, so `results/phase1_hf.json` claimed a fixture while the
markdown claimed `data/cot_eval.jsonl`. Both now come from `_load_items()`; a report whose provenance disagrees
with itself is worse than no report, because the number looks auditable.

## 20. Exports are the model owner's step, not this repository's

`scripts/export_model.py` converts a trained checkpoint to `.safetensors`, `.gguf` and `.wsmc`, and each path is
read back and verified after writing. It is a tool, not a deliverable: **producing an exported artifact is part of
your training run**, so this repo ships the converter and the format documentation rather than a converted model.
The one format this project owns is `.wsmc`, and the only thing it adds over the others is the prompt contract
(mode, system message, chat-template hash, tokenizer probe ids) travelling with the weights.
