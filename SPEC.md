# Wuding-SMC — Unified SMC Decoding Framework for Autoregressive LLM

**Version:** v1.0-final · Status: repository `SPEC.md`, execution-ready

> Positioning: An engineered variant of SMC decoding for autoregressive LLMs, built upon established sequential Monte Carlo / particle-filter text-generation literature (Lew et al., 2023, Sequential Monte Carlo Steering of Large Language Models; prior twisted SMC generation work). The contribution is the coordinated, quantified control stack of adaptive resampling, weighted trajectory scoring and diversity guardrails — not a novel foundational LLM architecture.

---

## 1. Unified Project Hierarchy (Baseline + Variant)

**Unified Project Name:** Wuding-SMC

| Layer | Name | Definition |
|---|---|---|
| Baseline | **NQPD** (Non-Quantized Particle Decoder) | Pure ancestral SMC; potential $\psi_t \equiv 1$; unbiased reference implementation. **Diversity filter off by default** — enabled only as a clearly labeled ablation, since a filtered NQPD is no longer a pure ancestral-SMC reference. |
| Variant | **PRMC** (Particle Residual Monte Carlo) | Built strictly upon verified NQPD; introduces twisted SMC potential function ($\psi_t \not\equiv 1$, Phase 2b only), adaptive ESS resampling threshold, controlled inter-particle diversity regularization, and residual-corrected weighted trajectory inference. |

### Phase Alignment

- **Phase 1:** Complete NQPD baseline verification — fixed mathematics, unbiased, stable reference. Reasoning-chain experiments at this phase reproduce the **Self-Consistency** baseline (§8.1), not a PRMC claim.
- **Phase 2a:** Ancestral SMC + rule-based post-hoc selection. $\psi_t \equiv 1$, weights untouched, target distribution unbiased. This is the controlled comparison **SMC pruning vs. majority voting** at matched token budget (§5.3). Cleanest and most defensible configuration; the name "PRMC" is **not** used here.
- **Phase 2b:** Twisted potential ($\psi_t \not\equiv 1$). Entered **only if** Phase 2a shows a real gain from SMC pruning itself. Signal source must be declared and an unbiasedness argument or an explicit distortion characterization provided before any benchmark comparison.
- **Phase 3:** Advanced regularization, learned trajectory evaluator, and high-performance kernel optimization.

> Naming discipline: NQPD = ancestral SMC. "PRMC" refers exclusively to the $\psi \not\equiv 1$ configuration of Phase 2b. Any Phase 2a result must be reported as "NQPD + rule post-hoc", never as PRMC.

---

## 2. Mathematical Formulation

### 2.1 Baseline Ancestral SMC (NQPD)

The target distribution is the native autoregressive model:

$$
p(x_{1:T}) = \prod_{t=1}^{T} p(x_t \mid x_{1:t-1})
$$

Weight update at step $t$ for particle $i$:

$$
w_t^{(i)} \propto w_{t-1}^{(i)} \cdot p(x_t^{(i)} \mid x_{1:t-1}^{(i)})
$$

In log space:

$$
\log w_t^{(i)} = \log w_{t-1}^{(i)} + \log p(x_t^{(i)} \mid x_{1:t-1}^{(i)})
$$

$\psi_t \equiv 1$ at all steps; no residual correction.

### 2.2 Twisted SMC Weight Update (PRMC, Corrected)

Define the twisted intermediate target distribution:

$$
\pi_t(x_{1:t}) \propto p(x_{1:t}) \cdot \psi_t(x_{1:t})
$$

where $\psi_t(x_{1:t})$ is a time-dependent potential function. The correct incremental weight update includes the previous-step potential in the denominator:

$$
w_t^{(i)} \propto w_{t-1}^{(i)} \cdot \frac{p(x_t^{(i)} \mid x_{1:t-1}^{(i)}) \cdot \psi_t(x_{1:t}^{(i)})}{\psi_{t-1}(x_{1:t-1}^{(i)})}
$$

This avoids cumulative potential drift: the final target distribution remains $p(x_{1:T}) \cdot \psi_T(x_{1:T})$, not $p \cdot \psi_T \cdot \psi_{T-1} \cdots \psi_1$.

**Boundary convention:** $\psi_0(x_0) \equiv 1$, so the $t=1$ step reduces to $w_1^{(i)} \propto w_0^{(i)} \cdot p(x_1^{(i)}) \cdot \psi_1(x_1^{(i)})$. $w_0^{(i)} = 1/N$ for all particles.

### 2.3 Residual Delta Potential (PRMC Core Definition)

$$
\Delta\psi_t^{(i)} = \frac{\psi_t(x_{1:t}^{(i)})}{\psi_{t-1}(x_{1:t-1}^{(i)})}
$$

$\Delta\psi_t$ is **per-particle**, not a global scalar: since $\psi_t$ depends on the trajectory $x_{1:t}$, two particles with different prefixes can carry different delta potentials at the same step.

- NQPD: $\Delta\psi_t^{(i)} \equiv 1$ → degenerates to unbiased ancestral SMC.
- PRMC: $\Delta\psi_t^{(i)}$ is controlled adaptively per step and per particle → twisted SMC residual correction.

### 2.4 Numerical Stability Rule

- Model forward pass, logits, hidden states: FP16 permitted for throughput.
- **All cumulative log-weight storage and ESS calculation: strictly FP32.** FP16 accumulation over long sequences risks underflow and precision loss that distorts weight comparison.
- **Token log-probability used in sampling and weight update is recomputed in FP32 over the retained support, after logits are cast from FP16.** "Retained support" means the top-k set, the top-p nucleus, or the full vocabulary when no truncation is applied. A rule written only for top-k silently fails under pure temperature or nucleus sampling; this formulation covers all three.

### 2.5 Resampling Specification

The resampling step is part of the algorithm, not an implementation detail: different schemes have different variance and reproduce differently. The following three parameters are normative.

**Method.** **Systematic resampling** by default (single uniform draw offset, cumulative-weight walk, $O(N)$, minimal variance). Multinomial resampling is available only as a **labeled ablation** (`resample=multinomial`) and must never be mixed into a table whose header says systematic. Residual resampling is out of scope for v1.0.

**Trigger.** Resample at step $t$ iff

$$
\mathrm{ESS}_t = \frac{\left(\sum_{i=1}^{N} w_t^{(i)}\right)^2}{\sum_{i=1}^{N} \left(w_t^{(i)}\right)^2} < \tau \cdot N, \qquad \tau = 0.5 \text{ (default)}
$$

$\tau$ is pinned in `configs/decoding.yaml`; the default 0.5 is the value every baseline number in this spec assumes. The 5–50% band in §12.5 is a **resulting** trigger-rate diagnostic, not an algorithm parameter — the two must not be conflated.

**Post-resampling weight reset.** After resampling, weights are **reset to uniform**:

$$
w_t^{(i)} \leftarrow \frac{1}{N} \quad \forall i, \qquad \log w_t^{(i)} \leftarrow -\log N \ \ (\text{FP32})
$$

Skipping this reset double-counts likelihood across resampling events and silently corrupts every downstream weight comparison. The reset applies to log-weights in FP32, immediately after duplication, before the next propagation step.

**Boundary conditions.** Resampling is disabled unconditionally when $N = 1$ (§5.2). Resampling does **not** reset or reallocate the KV cache; cache duplication follows §6.2 (full copy by default, lazy copy only under a §6.2 trigger).

---

## 3. Diversity Penalty: Three-Path Classification

Directly injecting similarity penalty into particle weights modifies the target distribution from $p$ to a distorted $p'$. The three mathematically clean routes:

### 3.1 Post-hoc Filter (Mathematically Clean — Off by Default in the Baseline)

- Particle weight update strictly follows original model $p$.
- Diversity metric only filters output candidate trajectories.
- Target distribution remains unbiased.
- No distribution distortion; mathematically clean for baseline comparison.
- **Default state: disabled.** The pure NQPD reference runs with this filter off. Turning it on produces a labeled variant (`nqpd+diversity`), reported separately and never merged into the baseline row.

### 3.2 Proposal Distribution Modification (Phase 2 Candidate — Practical Limitation)

- Sampling draws from a modified proposal $q$ with diversity regularization; importance weights carry correction $p/q$.
- **Practical constraint:** For a general LLM vocabulary, $q$ must be analytically computable to evaluate $p/q$. The only tractable forms are temperature / top-k / top-p modified distributions; diversity control applied only at the proposal level yields weak gain, comparable to beam search diversity penalties.
- Documented but not prioritized.

### 3.3 Twisted SMC Potential Embedding (Phase 3 Advanced Research)

- Diversity penalty encoded into $\psi_t$; target distribution becomes twisted.
- **Prerequisite:** Formal proof of unbiasedness (or explicit characterization of the distortion) before benchmarking against baseline.

### 3.4 Similarity Metric Options

Fixed per experiment; do not mix:
1. Token-sequence n-gram overlap
2. Hidden-state cosine distance
3. Learned trajectory discriminator score (Phase 3)

---

## 4. Streaming Output and Resampling Tension

### 4.1 Documented Invariant

Streaming output = real-time snapshot of the current maximum-weight particle.

- Subsequent resampling steps may discard or duplicate this particle trajectory.
- **Streaming tokens are non-committal approximations and are not guaranteed to match the final complete sampled sequence.**
- Benchmark logs record the streaming/final sequence divergence rate as a diagnostic metric.

### 4.2 Interactive UX Policy

A user who has already read streamed content may be confused if a later resample replaces it. Two acceptable policies, chosen per product surface:

- **Rollback notice:** on trajectory replacement, mark the superseded span visually and continue from the new branch, explicitly signalling the substitution.
- **Output lock:** freeze the streamed prefix once emitted and treat it as committed context; resampling only reorganizes the uncommitted suffix. This trades exploration freedom for output stability and must be reported as a distinct configuration, not silently mixed with free-streaming runs.

Neither policy is on by default in the research harness; both are recorded as separate configurations when evaluated.

---

## 5. Benchmark and Evaluation Protocol

### 5.1 Stochasticity Fairness

SMC decoding is stochastic; a single run is not comparable to deterministic beam search.

- All SMC configurations run across **5–10 independent random seeds**; report metric mean ± standard deviation.
- Mandatory diagnostic curves:
  - ESS (effective sample size) decay per step
  - Resampling trigger frequency per token
  - Inter-particle diversity trend

### 5.2 Mandatory Baseline Suite

| Baseline | Description | Role |
|---|---|---|
| **Self-Consistency** | $N$ independent samples + majority vote, matched $N$, matched token budget, matched temperature | **Direct control for the reasoning-chain claim.** Any PRMC reasoning benefit must beat this. |
| N=1 SMC | Resampling disabled unconditionally; ESS = 1 always; degenerates to pure ancestral sampling | Separates "particle-count gain" from "SMC mechanism gain" |
| Beam Search | Beam width = particle count $N$ | Deterministic control |
| Greedy Decoding | Single-path deterministic baseline | Lower bound |

The Self-Consistency row is non-optional: without it, every conclusion in §8 is unfalsifiable — a reviewer cannot tell whether PRMC pruning beats plain voting, or merely reproduces it at higher cost.

### 5.3 Compute Matching Rule (Mandatory)

"Equal $N$" alone is not a fair comparison. Self-Consistency and SMC consume computation differently:

- **Self-Consistency, one trial:** $N$ independent samples, each runs to EOS or $L_{max}$, then vote. Forward tokens ≈ $\sum_{i=1}^{N} \ell_i$.
- **SMC, one trial:** $N$ particles decoding in lockstep for $T$ steps; forward tokens ≈ $\sum_{t=1}^{T} a_t$, where $a_t$ is the number of active particles at step $t$.

When answers are short, $\sum_i \ell_i$ can fall far below $N \times T$, so matched-$N$ and matched-compute cannot always coexist. **$N$ is a design variable and is never adjusted to fix a compute gap.**

**Accounting rules:**

1. Fix $N$ identically across compared methods. Report the **actual forward-token total** for each configuration as a **configuration-level mean**, with the per-item distribution (median, IQR or percentiles) attached. The ±10% criterion is judged **on the configuration mean only**; per-item spread is reported for transparency and never used to pass or fail a comparison.
2. If configuration means differ by more than ±10%, adjust **$L_{max}$ first**, then temperature, and never $N$. Precedence matters: $L_{max}$ only truncates generation, while temperature changes the sampling distribution and therefore the effective difficulty of the task.
3. Any temperature adjustment applies **identically to both methods** — Self-Consistency and SMC run at the same new temperature, so "matched temperature" (§5.2) continues to hold after the adjustment. The value actually used is recorded in the results table header. **Never adjust temperature for one method only**; doing so converts a compute-matching correction into a difficulty confound.
4. If neither $L_{max}$ nor temperature reaches ±10%, open a **separate compute-matched sub-table** in which $N$ may differ across methods. That table must be explicitly labeled **"N unequal in this table"**, must state each method's $N$, and must not be merged with the matched-$N$ table or used to support claims phrased as "at equal $N$".

Beam search comparisons follow the same accounting: beam width $N$ yields $N$ forward passes per step but deterministic selection, so randomness remains a separate reported axis.

### 5.4 pass@k Definition and Aggregation Symmetry

**pass@k = $k$ independent full SMC generation runs**, not $k$ particles within one run. Aligned with code-generation benchmark conventions. Particles are internal exploration branches of a single SMC execution, not independent repeated trials.

Report three tiers: **pass@1, pass@10, pass@100**. Where compute forbids pass@100 across the full grid, mark it as a reduced subset with the exact run count stated.

**Aggregation asymmetry warning.** A Self-Consistency trial consumes $N$ samples internally and emits one voted answer, so its pass@1 already reflects $N$-way aggregation. A single SMC run emits one selected sequence. Comparing these directly is not apples-to-apples. Against Self-Consistency, report **two** numbers for SMC:

| Metric | Definition | Use |
|---|---|---|
| **SMC pass@k** | $k$ independent SMC runs, each emits one selected output sequence | Standard pass@k; compare against greedy / beam. Tiers: pass@1, pass@10, pass@100 |
| **SMC-vote pass@1** | **One** SMC run, collect the $N$ particle final answers, majority vote | The apples-to-apples comparison against Self-Consistency's $N$-way vote |

**SMC-vote pass@k for $k > 1$ is deliberately not defined.** "In-run voting" combined with "cross-run pass@k" has no standard semantics: it is neither $k$ independent trials (each trial is internally aggregated) nor a single trial. Reporting such a number manufactures ambiguity without adding information. Only the two layers above are reported.

Any claim that SMC beats Self-Consistency must be supported by **SMC-vote pass@1**, not SMC pass@k. Reporting only the latter constitutes an undeclared aggregation mismatch.

### 5.5 Datasets

| Task | Dataset | Scale / Subset |
|---|---|---|
| Grade-school math reasoning | GSM8K | Full test split (1,319) |
| Competition math | MATH-500 | Full (500) |
| Code generation | HumanEval | Full (164), pass@k per §5.4 |
| General knowledge | MMLU | **18-subject STEM split**, following the definition in the standard MMLU STEM protocol; the explicit subject list is pinned in `configs/mmlu_stem.yaml` and version-controlled with the results |

MMLU's "STEM split" is not standardized across papers. The subject list must be pinned in a config file and cited by revision hash alongside results; leaving it as "e.g. STEM split" makes cross-paper comparison impossible.

Any deviation from these splits (sampling down for speed, filtering unparseable items) must be declared, with the filtered count reported alongside results. Undeclared subsetting invalidates cross-paper comparison.

### 5.6 Reported Metrics

| Metric | Reported from | Notes |
|---|---|---|
| Self-Consistency vote accuracy | Phase 1 | Reference number; $N$ samples, majority vote |
| Greedy / Beam pass@1 | Phase 1 | Deterministic controls |
| NQPD pass@1 (single output) vs. greedy / beam | Phase 1 | Harness sanity check (Gate 1) |
| NQPD vote accuracy | Phase 1 | Should be statistically consistent with SC vote accuracy — see the CI rule below |
| SMC pass@k ($k$ = 1, 10, 100) | Phase 2a | Standard pass@k, one output per run |
| SMC-vote pass@1 | Phase 2a | One run, $N$-particle vote; the SC-comparable number |
| Actual forward-token total (config mean + per-item distribution) | Phase 1 onward | Feeds §5.3 matching; distribution attached always |
| Compute-matched sub-table entries | Phase 2a | Separate table, labeled "$N$ unequal" when applicable |
| Single-token latency | Phase 1 onward | Engineering, not quality |
| Throughput (tokens/second) | Phase 1 onward | Engineering |
| Peak VRAM | Phase 1 onward | Engineering |
| ESS decay curve | Phase 1 onward | Diagnostic; gates Gate 1 |
| Resampling trigger rate | Phase 1 onward | Diagnostic; target band 5–50% (§12.5) |
| Inter-particle diversity | Phase 2a | Undefined for SC — samples are not particles |
| Streaming/final divergence rate | Phase 1 onward | §4.1 diagnostic |

Phase 1 has no particles in the SMC sense and therefore reports no SMC-specific quality numbers; its reasoning metrics are the Self-Consistency baseline plus the deterministic controls.

**Sanity check: NQPD vote accuracy vs. SC vote accuracy.** These are not expected to be *identical*. NQPD particles become correlated after resampling — they share ancestors — while SC samples are independent, so NQPD's $N$-particle vote carries strictly larger variance even in a fully correct implementation. The correct criterion:

> The difference between NQPD vote accuracy and SC vote accuracy must lie **within the combined 95% confidence interval** of both estimates.

- **Difference within the combined CI** → expected, and not evidence of a bug. Particle correlation explains it; do not "fix" the implementation to chase SC's number.
- **Systematic gap larger than the combined CI** → implementation error, most likely one of three: weight accumulation (missing log-space update or FP32 violation), resampling weight reset (§2.5), or KV cache aliasing after duplication. Investigate those three before touching the hypothesis.

This preserves the sanity check's diagnostic function while avoiding the false alarm that a strict "within noise" reading would produce on every correct run.

---

## 6. KV Cache Memory Strategy

### 6.1 Corrected Memory Accounting

Per-sequence KV cache at FP16:

$$
\text{bytes} = 2 \times L \times H_{kv} \times d_{head} \times S \times 2
$$

($L$ = layers, $H_{kv}$ = KV heads under GQA, $d_{head}$ = head dim, $S$ = sequence length)

| Model | $L$ | $H_{kv}$ | $d_{head}$ | ctx 512, FP16 |
|---|---|---|---|---|
| Qwen2.5-1.5B (GQA) | 28 | 2 | 128 | ≈ 15 MB |
| Llama 3.2-1B (GQA) | 16 | 8 | 64 | ≈ 17 MB |
| Hypothetical non-GQA 32-layer | 32 | 32 | 128 | ≈ 268 MB |

**For a 1B-class GQA model at ctx 512, one particle's KV cache is ≈ 15–30 MB.** With $N=8$ and full duplication, peak KV ≈ 120–240 MB — comfortably within 24 GB. The earlier "2 GB per particle" figure was wrong by roughly two orders of magnitude and would have driven unnecessary engineering.

### 6.2 Lazy Copy: On-Demand, Not Default

Index mapping + copy-on-write is **not** the Phase 1 default. Full duplication is the default; lazy copy is enabled only when at least one condition holds:

- Model size ≥ 7B
- Context length ≥ 2048
- Particle count $N \geq 32$

Below those thresholds, the bookkeeping cost of index remapping exceeds the memory it saves. This keeps Phase 1 implementation simple and removes a large source of unnecessary complexity from the critical path.

### 6.3 Phase 2 Upgrade Path

When a trigger condition from §6.2 is met: full particle cache memory pool + batch unified cache scheduling, with copy-on-write only for trajectories that actually diverge after resampling.

---

## 7. Performance SLA (Hardware-Anchored)

### 7.1 Baseline Hardware

**RTX 4090 24 GB**

| Parameter | Value |
|---|---|
| Model size | 1B |
| Precision | 4-bit quantized weights, FP16 activations |
| Context length | 512 |
| Particle count $N$ | 8 |
| Batch size | 1 |
| Single-token latency target | ≤ 25 ms |

### 7.2 Hardware Offset Ranges

- A100: −8 to 10 ms relative to 4090 baseline
- T4: +20 to 40 ms relative to 4090 baseline

### 7.3 Tracked Engineering Metrics

- Per-particle KV-cache scaling overhead
- Peak VRAM
- Tokens/second throughput

> The prior "C++/CUDA code proportion ≥85%" indicator is discarded; line-count share is not a measurable performance target.

---

## 8. Reasoning Chain Integration

The decoder supplies exploration and selection, not reasoning ability. The backbone must produce stepwise reasoning; Wuding-SMC decides which of the produced paths survive.

### 8.1 Phase 1: Prompt CoT + N-Sample Aggregation (= Self-Consistency Baseline)

A single mechanism, described in two layers:

- **Prompt layer:** standard CoT template (step-by-step directive), applied to the shared prompt.
- **Aggregation layer:** $N$ **independent samples** each run one full CoT path to completion; final answers are aggregated by majority vote.

Together these constitute exactly the **Self-Consistency** baseline of §5.2. Phase 1 experiments on reasoning tasks are a reproduction of that baseline under the Wuding-SMC harness, establishing the reference number that SMC pruning must beat. No pruning, no potential function, no weight modification.

> **Terminology boundary:** "sample" here and "particle" in the SMC sense are different objects. Phase 1 involves **no particle propagation and no resampling** — each sample is generated independently from the model and discarded after voting. Writing "particles" at this stage would falsely imply SMC is already running.

### 8.2 Phase 2a: Ancestral SMC Pruning + Rule Post-hoc ($\psi_t \equiv 1$)

This is the **single controlled experiment** of the reasoning-chain line. Built on §8.1 with exactly one addition: SMC resampling during generation, so low-weight paths are pruned mid-trajectory instead of being run to completion.

- Potential function: $\psi_t \equiv 1$ throughout. The §2.2 twisted formula is **not active** in Phase 2a.
- Weights track pure model likelihood (§2.1).
- Rule verifier operates strictly as a post-hoc filter (§3.1); it does not touch weights, so the target distribution remains exactly $p$.
- Naming: results from this stage are reported as **"NQPD + rule post-hoc"**. Calling them PRMC is a mislabel.

**The question this stage answers:** at matched forward-token budget (§5.3), matched temperature, matched $N$, does mid-trajectory SMC pruning beat running all $N$ paths to completion and voting (Self-Consistency)?

Both sides report **SMC-vote pass@1 vs. SC vote accuracy** (§5.4) — the aggregated-to-aggregated comparison.

A null or negative result is a legitimate finding and must be reported as such. **This stage gates Phase 2b.**

### 8.3 Phase 2b: Twisted Potential ($\psi_t \not\equiv 1$)

Entered **only if** Phase 2a shows a measurable gain from SMC pruning itself. If Phase 2a is flat, Phase 2b does not run, and the twisted-potential line is recorded as "benefit unverified" rather than quietly attempted.

The signal source for $\psi_t$ must be declared explicitly. Three options, in order of increasing demand:

| Option | Signal source | Requirement |
|---|---|---|
| 1 | Continuous relaxation of the §8.4 rule score | Rule scores are not probabilities. Must show the induced target $\pi_t \propto p \cdot \psi_t$ is either unbiased for the quantity being reported, or quantify the induced distortion against the $\psi \equiv 1$ baseline |
| 2 | Self-consistency proxy score (within-trajectory agreement between early and later steps) | Same requirement as option 1; must state how the proxy relates to correctness probability |
| 3 | Deferred to Phase 3 learned evaluator (§8.5) | Full trained-scorer provenance declaration |

**Gate:** no benchmark comparison of a $\psi \not\equiv 1$ configuration is admissible without either (a) an unbiasedness argument, or (b) a quantified characterization of the distributional shift relative to the baseline. This applies to every option, including option 1 — "the potential is only a heuristic" is not an acceptable substitute for the argument when the claim is about pass@k on the native distribution.

**What "quantified distortion" concretely means.** Fix a probe set of 1,000 prompts (drawn once, seed-fixed, stored in `configs/distortion_probe.jsonl`). For each, compute the mean and 95th percentile of the per-step KL divergence between the $\psi \not\equiv 1$ next-token distribution and the $\psi \equiv 1$ next-token distribution, in nats. If the mean KL exceeds **0.1 nats**, the results table must carry the $\psi \equiv 1$ numbers in an adjacent column for every reported metric — the shifted configuration may not be shown alone. The threshold and probe set are version-controlled with the results; changing either requires re-running the affected comparisons.

### 8.4 Verifier Rule Set (Shared by 2a and 2b)

The "lightweight rule-based verifier" is exactly two rule families. No external PRM, no learned model.

**Rule family A — Format rules (weighted, additive):**
- Step numbering continuity (no skipped or repeated indices in a numbered derivation)
- Bracket / delimiter balance in mathematical expressions
- Presence and well-formedness of a declared final-answer marker (e.g. `\boxed{}`)
- Termination check: no truncated sentence or dangling operator at sequence end

**Rule family B — Arithmetic verification (hard-error veto):**
- Parse each standalone equation and check left/right numerical consistency (symbolic evaluation, e.g. SymPy)
- Chained-equality propagation: verify that a value carried across steps is preserved
- Unit / magnitude sanity flags for gross errors

**Aggregation rule (fixed, reproducible):**

- Family A contributes a **weighted sum** of its boolean results. Weights are pinned in `configs/verifier.yaml`, version-controlled, and frozen for the duration of a reported experiment. Default weights: step-numbering 0.2, delimiter balance 0.2, answer-marker presence 0.4, termination 0.2.
- Family B is **one-vote veto**: any hard error (equation inconsistency, broken chained equality) forces the trajectory score to the minimum, regardless of Family A. Unit/magnitude flags are advisory and do not veto.
- Final score is used for **ranking only, never threshold screening**. The Phase 2a post-hoc filter is defined as *"select the particle with the highest score; ties broken by weight, then by particle index"*. No absolute cutoff exists, so no threshold needs tuning.

- **In Phase 2a:** the ranked score drives selection only (§3.1). Weights untouched, distribution unbiased.
- **In Phase 2b:** the score may be converted into $\psi_t$ only under the §8.3 gate.

**Explicitly excluded from both 2a and 2b:** any external process reward model. If a PRM is introduced later, its source, version, license, and training data lineage must be declared, and results reported both with and without it to defuse "scored by an outside verifier" criticism.

### 8.5 Phase 3: Learned Trajectory Evaluator

- A trained scorer replaces or augments the rule set.
- Score becomes a candidate signal for $\psi_t$ (§3.3), subject to the same §8.3 gate.
- Must be benchmarked against the §8.4 rule-based filter as an ablation, not as a silent upgrade.

### 8.6 Boundary

- Backbone model: generates tokens, holds implicit knowledge.
- Wuding-SMC: particle propagation, resampling, KV management.
- Trajectory reasoner: verification and selection only.
- The decoder cannot supply facts the backbone does not know; it can only flag unreliable trajectories as unreliable.

---

## 9. Module Boundaries

### 9.1 Tokenizer

- **Phase 1–2:** Reuse the official tokenizer bundled with the pretrained base model. A custom tokenizer is orthogonal to the core PRMC decoding mechanism.
- **Phase 3+:** Custom BPE tokenizer only if training a bespoke base model from scratch.

### 9.2 Dialogue Context Manager

- Token-budgeted sliding-window trimming
- Multi-turn dialogue state persistence
- Standardized chat template binding (training/inference consistency enforced)

### 9.3 Particle Pool Snapshot System

- Step-level recording of particle sequence, hidden state, log-weight, survival marker
- Forward / backward inspection and reset for debugging

### 9.4 Generation Router

- Configurable output selection: maximum-weight particle, weighted distribution fusion, top-K candidate branches, probability-weighted sampling

### 9.5 Reproducibility Artifacts (Version-Controlled Registry)

Every quantity the spec fixes by configuration lives in a versioned file, and every results table cites the revision hash of the files it used. Without this, none of the numbers are reproducible.

| File | Contents | Consumed by |
|---|---|---|
| `configs/verifier.yaml` | Family A rule weights; Family B hard-error list; tie-break order | §8.4 |
| `configs/mmlu_stem.yaml` | Explicit 18-subject list for the MMLU STEM split | §5.5 |
| `configs/distortion_probe.jsonl` | The fixed 1,000-prompt probe set, with seed | §8.3 |
| `configs/decoding.yaml` | $L_{max}$, temperature, top-k/top-p, ESS threshold, resampling trigger | §5.3, §6 |
| `configs/seeds.yaml` | Seed list (5–10 seeds) for all stochastic runs | §5.1 |

Rule: changing any of these files invalidates cached results that depend on it. The revision hash is printed in the results table header, not in the appendix.

---

## 10. Technical Tier Division

### 10.1 Python — Model & Algorithm Working Tier

Primary environment for hypothesis iteration, ablation, benchmark orchestration and dialogue state logic.

- PyTorch for model forward passes, gradient pipelines, LoRA/QLoRA fine-tuning
- Experiment scheduling, ESS logging, seed management, chat template binding
- FastAPI wrapper for dialogue service, parameter routing, result collection

### 10.2 C++ / CUDA — Low-Latency Inference Kernel Tier

Hosts all hot-path compute for production deployment: batched particle propagation, parallel systematic resampling, static memory arena, cache-aligned particle state layout, KV-cache copy / prune logic, CUDA kernels for batch forward and entropy/ESS reduction.

**Migration trigger — any one condition is sufficient:**

- Python prototype exceeds **35 ms per token** on RTX 4090 at the §7.1 configuration
- Particle count $N > 16$
- Batch size required $> 1$
- Deployment target demands CUDA-graph capture or fixed-shape static allocation

Below all four thresholds, Python remains the working tier; porting early costs iteration speed for latency no experiment can detect.

---

## 11. Core Risk Inventory

1. **N-fold linear compute overhead:** Each token step requires $N$ forward passes; benchmarks must report compute budget and verify whether quality gains justify the overhead.
2. **Weight degeneracy and diversity collapse:** Weights concentrate on a small subset after several steps; mitigated by ESS adaptive resampling + post-hoc diversity filter. Threshold calibration remains empirical.
3. **KV cache memory pressure (conditional):** At 1B / ctx 512 / $N \leq 16$, full duplication is cheap (≤ ~480 MB) and lazy copy is unnecessary. Full duplication becomes the bottleneck only when a §6.2 trigger is crossed (≥ 7B, ctx ≥ 2048, or $N \geq 32$) **and** lazy copy proves insufficient at that scale.
4. **FP16 long-sequence numerical instability:** Resolved by FP32 log-weight accumulation and FP32 log-prob recomputation over the retained support (§2.4).
5. **Twisted potential distribution bias:** Enabled only after an unbiasedness argument or quantified distortion characterization (§8.3 gate); Phase 1 / 2a remain unbiased.
6. **SMC stochastic evaluation variance:** Resolved via multi-seed statistical evaluation with mean ± std.
7. **Streaming/final sequence divergence:** Documented and logged as a diagnostic; not treated as a bug.
8. **Confounding with Self-Consistency:** Any reasoning gain must be reported via SMC-vote pass@1 against the matched SC vote accuracy with matched forward-token budget (§5.3, §5.4); otherwise the result attributes voting's benefit to SMC.
9. **Phase inflation:** Claiming PRMC results while running $\psi \equiv 1$. Guarded by the naming discipline in §1 and the Phase 2a/2b split.

---

## 12. Development Roadmap

### Phase 1 — Python Prototype (NQPD)

- Standard ancestral SMC loop ($\psi_t \equiv 1$)
- Adaptive ESS-triggered resampling
- Post-hoc diversity filter **off** by default; enabled only as a labeled `nqpd+diversity` ablation (§3.1)
- Streaming output with divergence logging; rollback / lock policy as separate configs (§4.2)
- Full benchmark suite: self-consistency, greedy, beam, N=1 ancestral; 5–10 seeds; datasets per §5.5
- Compute-matched sub-table per §5.3
- Reasoning experiments reproduce the Self-Consistency baseline (§8.1)

### Phase 2a — Ancestral SMC Pruning + Rule Post-hoc

- SMC resampling with $\psi_t \equiv 1$; **no potential function**
- Rule-based format + arithmetic verifier as post-hoc filter only (§8.4)
- Controlled comparison: SMC pruning vs. Self-Consistency voting at matched forward-token budget (§5.3)
- Reported as **SMC-vote pass@1 vs. SC vote accuracy** (§5.4)
- Naming: "NQPD + rule post-hoc"; **not** PRMC
- C++/CUDA port only if a §10.2 trigger fires

### Phase 2b — Twisted Potential (conditional)

- Entered only after a Phase 2a Go decision (§12.5)
- Twisted residual weight with validated per-particle $\Delta\psi_t^{(i)}$
- Declared signal source (rule-score relaxation / self-consistency proxy / deferred to Phase 3)
- Unbiasedness argument or quantified distortion characterization required before any benchmark
- Results reported alongside the Phase 2a baseline, not in place of it

### Phase 3 — Advanced Research

- Learned trajectory evaluator, benchmarked against the §8.4 rule-based filter
- Candidate insertion into $\psi_t$ under the same §8.3 gate
- Lazy copy / memory pool only if a §6.2 trigger is crossed
- Custom BPE tokenizer (only if training a bespoke base model)

### 12.5 Go / No-Go Criteria

A solo project needs explicit stopping rules as much as a roadmap. Each gate is evaluated on the §5.5 datasets with 5–10 seeds, using mean ± standard deviation.

**Gate 1 — End of Phase 1 (does the harness work?)**

| Condition | Action |
|---|---|
| NQPD ($N=8$) pass@1 on GSM8K falls more than 1 std **below** beam search ($N=8$) | SMC main line continues, but the reasoning-chain line is downgraded to a low-priority side track |
| NQPD pass@1 is statistically indistinguishable from greedy | **Do not scale up the experiment.** Audit the implementation: resampling trigger, ESS computation, weight accumulation order. A correct SMC at $N=8$ should differ from greedy at all |
| NQPD pass@1 within 1 std of beam **and** the machine-dynamics criteria below hold | Proceed to Phase 2a |

**Machine-dynamics criteria (replacing the unmeasurable "genuine particle turnover"):**

Both must hold across the seed set; each is directly loggable from the harness.

1. **Resampling trigger rate ∈ [5%, 50%]** — the fraction of decoding steps at which resampling fires. Below 5%: weights never differentiated, the run is effectively ancestral sampling and Phase 2a would test nothing. Above 50%: degeneracy is too aggressive, resampling is thrashing and diversity is collapsing.
2. **ESS crosses below $N/2$ at least once and later recovers above $N/2$** — evidence that the weight distribution actually contracts and then re-spreads under resampling, rather than sitting flat or collapsing permanently.

If either fails, the problem is the resampling/weighting implementation, not the hypothesis; fix and re-run rather than proceeding.

**Gate 2 — End of Phase 2a (is SMC pruning worth anything?)**

| Condition | Action |
|---|---|
| SMC-vote pass@1 **does not exceed** Self-Consistency vote accuracy at matched forward-token budget | **Do not enter Phase 2b.** Record the twisted-potential line as "benefit unverified" and stop there. This is a complete, publishable negative result |
| Gain exists but is ≤ 1 std | Extend seeds before deciding; do not treat a marginal gap as a green light |
| Gain > 1 std **and** the comparison satisfies §5.3 compute matching (configuration means within ±10%) | Proceed to Phase 2b |

The two clauses in the last row are **AND**, not a single threshold: compute matching is a precondition for the comparison to count at all, while the 1-std margin is the effect-size requirement. An unmatched-budget comparison cannot unlock Phase 2b no matter how large the apparent gain.

**Gate 3 — Entry to Phase 2b (is the potential defensible?)**

| Condition | Action |
|---|---|
| No unbiasedness argument **and** no quantified distortion characterization | **No benchmark comparison.** The configuration may be described, never scored |
| Argument present, distortion bounded and stated | Benchmark against the Phase 2a baseline; report both |

**Gate 4 — Engineering (is the port justified?)**

Any §10.2 trigger → port. No trigger → stay in Python regardless of how much CUDA work seems appealing.

The default outcome, honestly stated: most of this project's value is realized at Gate 2 regardless of whether Phase 2b ever runs. If Phase 2a fails, the deliverable is a well-instrumented, reproducible negative result on SMC pruning for reasoning — which is a legitimate contribution and should be written up as such rather than quietly abandoned.

---

## 13. Academic Contribution Statement

Wuding-SMC does **not** claim novelty over SMC decoding or particle-filter text generation literature. Its defensible contributions are **novel and quantified** in the engineering sense:

1. Unified baseline/variant two-layer SMC decoding stack for LLM, with explicit naming discipline separating ancestral SMC from twisted SMC
2. Standard twisted SMC weight update (following existing literature), implemented with per-particle $\Delta\psi_t^{(i)}$ and an explicit $\psi_0 \equiv 1$ boundary convention
3. ESS adaptive threshold resampling + post-hoc diversity regularization stack
4. Stable mixed-precision particle numerical scheme (FP16 forward, FP32 weights, FP32 log-prob over retained support)
5. Demand-triggered lazy-indexed particle KV cache scheduling, with quantified activation thresholds
6. Standardized statistical evaluation protocol for SMC-LLM decoding: compute-matched budgets, aggregation-symmetric comparison against Self-Consistency, and explicit Go/No-Go gates

All engineering combinations are novel, quantified, structured, and verifiable. No overclaiming of architecture novelty.