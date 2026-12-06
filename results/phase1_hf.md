### Phase 1 reduced grid — NQPD vs baselines

`status: internal`

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
seeds: N=1  temperature=1.0  L_max=48  N_particles=8
```

| method | pass@1 % selected (§5.4 layer 1) | pass@1 % vote (§5.4 layer 2) | fwd tokens mean | fwd tokens median |
|---|---|---|---|---|
| smc | 100.00 ± 0.00 | 95.83 ± 0.00 | 1125 | 1120 |
| sc | 91.67 ± 0.00 | 91.67 ± 0.00 | 1125 | 1120 |
| greedy | 95.83 ± 0.00 | 95.83 ± 0.00 | 141 | 140 |
| beam | 95.83 ± 0.00 | 95.83 ± 0.00 | 1180 | 1144 |
| n1 | 66.67 ± 0.00 | 66.67 ± 0.00 | 141 | 140 |

- local jsonl data/cot_eval.jsonl (n=24, limit=24)
- items: 24
- seeds: [0]

<sub>
actual forward tokens: configuration mean ± per-item p05–p95 (see JSON for full distribution)<br>
dataset: local jsonl data/cot_eval.jsonl (n=24, limit=24)<br>
seeds: [0]<br>
SMC dynamics over 24 runs: trigger rate 0.000–0.000 (criterion [0.05, 0.50]), min ESS 4.59/8 (criterion <4.0 then recover)<br>
wall clock: 40.2s<br>
backbone: HF checkpoints/tiny_hf_cpu (float32) · 07010e080e13<br>
status=internal: harness self-test numbers, not paper results<br>
compute matching §5.3: SMC vs SC gap 0.01% -> MATCHED, SMC vs greedy gap 87.50% -> UNMATCHED<br>
§5.6 vote sanity: NQPD vote 95.83% vs SC vote 91.67%, delta 4.17% -> expected (particle correlation)<br>
smc vote accuracy 95.83% [87.50%, 100.00%] (bootstrap 2000 over 24 items)<br>
sc vote accuracy 91.67% [79.17%, 100.00%] (bootstrap 2000 over 24 items)<br>
greedy vote accuracy 95.83% [87.50%, 100.00%] (bootstrap 2000 over 24 items)<br>
beam vote accuracy 95.83% [87.50%, 100.00%] (bootstrap 2000 over 24 items)<br>
n1 vote accuracy 66.67% [45.83%, 83.33%] (bootstrap 2000 over 24 items)<br>
gate 1 machine dynamics: 0/24 N>1 runs pass<br>
</sub>

### Gate 1 machine dynamics

- runs with N>1: 24, passing: 0
- resampling trigger rate: 0.000 – 0.000 (criterion [0.05, 0.50])
- minimum ESS reached: 4.59 / 8 (criterion: dip below 4.0 and recover)

> A failing run is an implementation signal, not a hypothesis result (§12.5). Here
> particles of a small fine-tuned backbone agree on the first few tokens, so
> the weights never contract far enough to dip below N/2 — the mechanism itself is exercised at T=2.5 in
> `results/gates.md`, and the weighting algebra is pinned by the statistical tests in
> `tests/test_potential.py`.
