### Phase 1 reduced grid — NQPD vs baselines

`status: internal`

```
configs: decoding@a3c78ca505ec verifier@86f71f068311 mmlu_stem@2054ac313dc1 distortion_probe@35bfbaae63d7 seeds@c51da9b47186
seeds: N=1  temperature=1.0  L_max=512  N_particles=8
```

| method | pass@1 % selected (§5.4 layer 1) | pass@1 % vote (§5.4 layer 2) | fwd tokens mean | fwd tokens median |
|---|---|---|---|---|
| smc | 5.00 ± 0.00 | 5.00 ± 0.00 | 1555 | 1559 |
| sc | 0.00 ± 0.00 | 0.00 ± 0.00 | 3219 | 3223 |
| greedy | 0.00 ± 0.00 | 0.00 ± 0.00 | 622 | 622 |
| beam | 0.00 ± 0.00 | 0.00 ± 0.00 | 4972 | 4976 |
| n1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 622 | 622 |

- local jsonl data/cot_eval.jsonl (n=20, limit=20)
- items: 20
- seeds: [0]

<sub>
actual forward tokens: configuration mean ± per-item p05–p95 (see JSON for full distribution)<br>
dataset: local jsonl data/cot_eval.jsonl (n=20, limit=20)<br>
seeds: [0]<br>
SMC dynamics over 20 runs: trigger rate 0.004–0.004 (criterion [0.05, 0.50]), min ESS 1.06/8 (criterion <4.0 then recover)<br>
wall clock: 205.7s<br>
backbone: HF /tmp/ckt (float32) · 07010e080e13<br>
status=internal: harness self-test numbers, not paper results<br>
compute matching §5.3: SMC vs SC gap 51.69% -> UNMATCHED, SMC vs greedy gap 60.04% -> UNMATCHED<br>
§5.6 vote sanity: NQPD vote 5.00% vs SC vote 0.00%, delta 5.00% -> expected (particle correlation)<br>
smc vote accuracy 5.00% [0.00%, 15.00%] (bootstrap 2000 over 20 items)<br>
sc vote accuracy 0.00% [0.00%, 0.00%] (bootstrap 2000 over 20 items)<br>
greedy vote accuracy 0.00% [0.00%, 0.00%] (bootstrap 2000 over 20 items)<br>
beam vote accuracy 0.00% [0.00%, 0.00%] (bootstrap 2000 over 20 items)<br>
n1 vote accuracy 0.00% [0.00%, 0.00%] (bootstrap 2000 over 20 items)<br>
gate 1 machine dynamics: 0/20 N>1 runs pass<br>
</sub>

### Gate 1 machine dynamics

- runs with N>1: 20, passing: 0
- resampling trigger rate: 0.004 – 0.004 (criterion [0.05, 0.50])
- minimum ESS reached: 1.06 / 8 (criterion: dip below 4.0 and recover)

> A failing run is an implementation signal, not a hypothesis result (§12.5). Here
> particles of a small fine-tuned backbone agree on the first few tokens, so
> the weights never contract far enough to dip below N/2 — the mechanism itself is exercised at T=2.5 in
> `results/gates.md`, and the weighting algebra is pinned by the statistical tests in
> `tests/test_potential.py`.
