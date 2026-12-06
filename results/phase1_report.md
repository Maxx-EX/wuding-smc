### Phase 1 reduced grid — NQPD vs baselines

`status: internal`

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
seeds: N=1  temperature=1.0  L_max=64  N_particles=8
```

| method | pass@1 % selected (§5.4 layer 1) | pass@1 % vote (§5.4 layer 2) | fwd tokens mean | fwd tokens median |
|---|---|---|---|---|
| smc | 100.00 ± 0.00 | 50.00 ± 0.00 | 584 | 584 |
| sc | 100.00 ± 0.00 | 100.00 ± 0.00 | 584 | 584 |
| greedy | 50.00 ± 0.00 | 50.00 ± 0.00 | 73 | 73 |
| beam | 50.00 ± 0.00 | 50.00 ± 0.00 | 628 | 584 |
| n1 | 100.00 ± 0.00 | 100.00 ± 0.00 | 73 | 73 |

- synthetic_cot fixture (n=2, ops=+,-) — NOT a benchmark dataset
- items: 2
- seeds: [0]

<sub>
actual forward tokens: configuration mean ± per-item p05–p95 (see JSON for full distribution)<br>
dataset: synthetic_cot fixture (n=2, ops=+,-) — NOT a benchmark dataset<br>
seeds: [0]<br>
SMC dynamics over 2 runs: trigger rate 0.000–0.000 (criterion [0.05, 0.50]), min ESS 7.94/8 (criterion <4.0 then recover)<br>
wall clock: 1.8s<br>
backbone: ToyGPT 0.81M (CPU reference)<br>
status=internal: harness self-test numbers, not paper results<br>
compute matching §5.3: SMC vs SC gap 0.00% -> MATCHED, SMC vs greedy gap 87.50% -> UNMATCHED<br>
§5.6 vote sanity: NQPD vote 50.00% vs SC vote 100.00%, delta 50.00% -> expected (particle correlation)<br>
smc vote accuracy 50.00% [0.00%, 100.00%] (bootstrap 2000 over 2 items)<br>
sc vote accuracy 100.00% [100.00%, 100.00%] (bootstrap 2000 over 2 items)<br>
greedy vote accuracy 50.00% [0.00%, 100.00%] (bootstrap 2000 over 2 items)<br>
beam vote accuracy 50.00% [0.00%, 100.00%] (bootstrap 2000 over 2 items)<br>
n1 vote accuracy 100.00% [100.00%, 100.00%] (bootstrap 2000 over 2 items)<br>
gate 1 machine dynamics: 0/2 N>1 runs pass<br>
</sub>

### Gate 1 machine dynamics

- runs with N>1: 2, passing: 0
- resampling trigger rate: 0.000 – 0.000 (criterion [0.05, 0.50])
- minimum ESS reached: 7.94 / 8 (criterion: dip below 4.0 and recover)

> A failing run is an implementation signal, not a hypothesis result (§12.5). Here
> the 0.81M reference backbone's particles agree almost everywhere, so the
> weights never contract far enough to dip below N/2 — the mechanism itself is exercised at T=2.5 in
> `results/gates.md`, and the weighting algebra is pinned by the statistical tests in
> `tests/test_potential.py`.
