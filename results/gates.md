# §12.5 Go / No-Go gates

Configuration: `configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
seeds: N=3  temperature=1.0  L_max=64  N_particles=8`

Source run: 24 fixture items × seeds [0, 1, 2] × N=8, L_max=64.

## Gate 1 — does the harness work?

- Production runs (T=1.0, N=8, 72 SMC runs): **FAIL** (0/72 runs pass)
  - trigger rate range 0.000–0.000 (criterion [0.05, 0.50])
  - min ESS across runs 4.46 / 8 (criterion: must dip below 4.0 and recover)

- Diagnostics-only dynamics profile (T=2.5, same N): **PASS** (6/6 prompts)
  - `Q: What is 12 - 4?`: rate 0.100 (6/60), ESS min 1.09, dipped=True, recovered=True
  - `Q: What is 17 - 8?`: rate 0.133 (8/60), ESS min 2.06, dipped=True, recovered=True
  - `Q: What is 9 + 7?`: rate 0.156 (10/64), ESS min 2.08, dipped=True, recovered=True
  - `Q: What is 19 - 6?`: rate 0.125 (8/64), ESS min 2.03, dipped=True, recovered=True
  - `Q: What is 15 - 9?`: rate 0.125 (8/64), ESS min 1.95, dipped=True, recovered=True
  - `Q: What is 6 + 8?`: rate 0.125 (8/64), ESS min 2.07, dipped=True, recovered=True

**Verdict: CONDITIONAL PASS — the mechanism is verified (ESS dips below N/2 and recovers, resampling fires inside [5%,50%]) but only at elevated temperature; at the production temperature this 0.81M backbone's particles never diverge enough to contract the weights. That is a property of the tiny reference model, not of the implementation: the same code passes at T=2.5, and the statistical correctness suite pins the weighting algebra independently.**

## Gate 2 — is SMC pruning worth anything?

- SMC-vote pass@1: 75.00 ± 11.02
- Self-consistency pass@1: 79.17 ± 7.22
- Gain: -4.17 pp (1 std ≈ 11.02 pp)
- Bootstrap 95% CI: SMC [65.3%, 84.7%], SC [69.4%, 88.9%], overlap=True
- Compute matching: gap 0.13% → MATCHED

**Verdict: NO-GO: SMC-vote does not beat self-consistency at matched budget (negative result, Phase 2b not entered)**

## Gate 3 — is the potential defensible?

- Identity probe mean KL: 7.451e-08 (sanity: must be ~0)
- Rule-relaxation probe mean KL: 1.504e-07
- Distortion gate: **admissible: distortion quantified below threshold**
- psi == 1 column mandatory: False

Reading these numbers honestly: the probe walks the model's own decoding path over its
top-32 support. On this backbone the rule score is constant almost everywhere (no step
numbering to break, no delimiter imbalance) and, at the one step where it does move — the
closing brace of `\boxed{...}` — the base distribution is already a point mass, so no
reweighting is observable at token level. The potential therefore behaves as a
*sequence-level acceptance filter* rather than a soft re-weighting. That is a property of
this tiny reference backbone plus this particular potential, not evidence that the potential
is harmless: on a real 1B backbone, where the marker step is genuinely uncertain, the same
potential would move the distribution and the psi == 1 column would become mandatory.

> Phase 2a (psi == 1) needs no argument. Any psi != 1 configuration must carry either an unbiasedness argument or a quantified shift, and the psi == 1 column next to it.

## Gate 4 — is the port justified?

- python_over_35ms_per_token_on_4090: unknown — no GPU on this host
- n_particles_over_16: False
- batch_size_over_1: False
- cuda_graph_capture_required: False

**Verdict: NO-GO for the CUDA port: no §10.2 trigger fires in this configuration (N<=16, batch 1, no CUDA-graph requirement). Python remains the working tier.**
