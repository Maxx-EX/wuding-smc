### Phase 1 reduced grid — NQPD vs baselines

`status: internal`

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
seeds: N=3  temperature=1.0  L_max=64  N_particles=8
```

| method | pass@1 % selected (§5.4 layer 1) | pass@1 % vote (§5.4 layer 2) | fwd tokens mean | fwd tokens median |
|---|---|---|---|---|
| smc | 100.00 ± 0.00 | 75.00 ± 11.02 | 607 | 608 |
| sc | 79.17 ± 7.22 | 79.17 ± 7.22 | 608 | 608 |
| greedy | 87.50 ± 0.00 | 87.50 ± 0.00 | 76 | 76 |
| beam | 83.33 ± 0.00 | 83.33 ± 0.00 | 643 | 624 |
| n1 | 69.44 ± 8.67 | 69.44 ± 8.67 | 76 | 76 |

- dataset: synthetic_cot fixture (n=24, ops=+,-) — NOT a benchmark dataset
- items: 24
- seeds: [0, 1, 2]

<sub>
actual forward tokens: configuration mean ± per-item p05–p95 (see JSON for full distribution)<br>
dataset: dataset: synthetic_cot fixture (n=24, ops=+,-) — NOT a benchmark dataset<br>
seeds: [0, 1, 2]<br>
SMC dynamics over 72 runs: trigger rate 0.000–0.000 (criterion [0.05, 0.50]), min ESS 4.46/8 (criterion <4.0 then recover)<br>
wall clock: 62.5s<br>
backbone: ToyGPT 0.81M (CPU reference)<br>
status=internal: harness self-test numbers, not paper results<br>
compute matching §5.3: SMC vs SC gap 0.13% -> MATCHED, SMC vs greedy gap 87.47% -> UNMATCHED<br>
§5.6 vote sanity: NQPD vote 75.00% vs SC vote 79.17%, delta 4.17% -> expected (particle correlation)<br>
smc vote accuracy 75.00% [65.28%, 84.72%] (bootstrap 2000 over 72 items)<br>
sc vote accuracy 79.17% [69.44%, 88.89%] (bootstrap 2000 over 72 items)<br>
greedy vote accuracy 87.50% [79.17%, 94.44%] (bootstrap 2000 over 72 items)<br>
beam vote accuracy 83.33% [75.00%, 91.67%] (bootstrap 2000 over 72 items)<br>
n1 vote accuracy 69.44% [58.33%, 79.17%] (bootstrap 2000 over 72 items)<br>
gate 1 machine dynamics: 0/72 N>1 runs pass<br>
</sub>

### Gate 1 machine dynamics

- runs with N>1: 72, passing: 0
- resampling trigger rate: 0.000 – 0.000 (criterion [0.05, 0.50])
- minimum ESS reached: 4.46 / 8 (criterion: dip below 4.0 and recover)

> A failing run is an implementation signal, not a hypothesis result (§12.5). On this
> 0.81M reference backbone the particles agree almost everywhere, so the weights never
> contract far enough to dip below N/2 — the mechanism itself is exercised at T=2.5 in
> `results/gates.md`, and the weighting algebra is pinned by the statistical tests in
> `tests/test_potential.py`.
