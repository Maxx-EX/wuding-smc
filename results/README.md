# results/ — citation rules

Every results table in this repo cites the git revision hash of the five config files listed in SPEC §9.5:

- `configs/verifier.yaml`
- `configs/mmlu_stem.yaml`
- `configs/distortion_probe.jsonl`
- `configs/decoding.yaml`
- `configs/seeds.yaml`

**Tables without a hash are drafts and must not be cited.**

## Required table header

```
configs: decoding@<sha> verifier@<sha> mmlu_stem@<sha> distortion_probe@<sha> seeds@<sha>
seeds: N=<count>  temperature=<value>  L_max=<value>  N_particles=<value>
```

## Required table footer

- Actual forward-token total (configuration mean + per-item distribution) — SPEC §5.3
- Trigger rate and ESS crossing evidence — SPEC §12.5 Gate 1
- Any deviation from the declared dataset split, with filtered item count — SPEC §5.5

## Status labels

Every table carries exactly one:

| Label | Meaning |
|---|---|
| `draft` | Not citable. Config hash missing or incomplete. |
| `internal` | Config and seeds pinned; not yet through the §12.5 gate it belongs to. |
| `gate-passed` | Survived the relevant Go/No-Go gate; citable in a writeup. |
| `negative-result` | Completed experiment whose hypothesis failed; citable as a negative result. |

A `negative-result` table is a first-class deliverable. Nothing in this repo should be quietly deleted because it did not show a gain — SPEC §12.5 Gate 2 makes that outcome an explicit, publishable endpoint.

## Naming

```
results/<dataset>/<method>__n<N>__t<temperature>__seedset<sha7>.md
```

Method tags: `greedy`, `beam`, `sc`, `nqpd`, `nqpd+diversity`, `prmc` (PRMC strictly for psi != 1, per SPEC §1 naming discipline).

## TODO

- [ ] Populate `configs/distortion_probe.jsonl` to 1000 real prompts and freeze
- [ ] Verify MMLU STEM subject list against pinned lm-eval version
- [ ] Pin sympy version used by the arithmetic verifier
- [ ] Add the benchmark runner that emits headers/footers automatically