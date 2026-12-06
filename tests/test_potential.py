"""Twisted SMC potential: per-particle Delta-psi and the no-drift property (§2.2, §2.3).

The decisive test is statistical, against an exactly enumerable model:

* with psi == 1 the weighted particle distribution must equal p(x) — the NQPD reference;
* with psi != 1 the weighted distribution must equal the *twisted* target p(x) * psi_T(x);
* the naive implementation that forgets the psi_{t-1} denominator must visibly miss that
  target, which is the entire reason §2.2 writes the denominator out explicitly.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from wuding_smc.config import DecodeSpec, PotentialSpec
from wuding_smc.decoder import SMCDecoder
from wuding_smc.particles import ParticlePool
from wuding_smc.potential import delta_log_psi, delta_psi
from wuding_smc.utils import normalized_weights


class PrefixCountPotential:
    """psi_t(prefix) = exp(gamma * #{positions equal to `token`}), a pure prefix function."""

    kind = "test_prefix_count"

    def __init__(self, gamma: float = 1.0, token: int = 2):
        self.gamma = gamma
        self.token = token

    def reset(self, n_particles: int) -> None:
        return None

    def log_psi(self, seqs: torch.Tensor, step: int, hidden: torch.Tensor | None = None) -> torch.Tensor:
        counts = (seqs == self.token).sum(dim=1).float()
        return self.gamma * counts

    def on_resample(self, order: torch.Tensor) -> None:
        return None


def _weighted_distribution(output, n_tokens: int) -> dict[tuple[int, ...], float]:
    w = normalized_weights(output.log_weights)
    dist: dict[tuple[int, ...], float] = {}
    for i in range(output.particle_tokens.size(0)):
        seq = tuple(output.particle_tokens[i].tolist()[:n_tokens])
        dist[seq] = dist.get(seq, 0.0) + float(w[i].item())
    return dist


def _two_phase_spec(registry, n_particles: int, max_new_tokens: int, **kwargs) -> DecodeSpec:
    return registry.decoding.replace(
        phase="2b",
        n_particles=n_particles,
        max_new_tokens=max_new_tokens,
        potential=PotentialSpec(kind="rule_relaxation", beta=1.0, delta_clip=None,
                                signal_source_declared=True),
        **kwargs,
    )


def test_nqpd_matches_the_exact_model_distribution(table_backend, registry):
    """psi == 1, unbiased profile: the weighted particles must reproduce p(x) itself.

    `proposal=uniform_support` + `weights.mode=ratio` is the configuration in which the SPEC
    §2.1 update is exactly an importance weight (the *default* profile tilts the weighted
    measure to p^2 — quantified in the next test, not hidden).
    """
    n_tokens, n = 4, 9000
    spec = registry.decoding.replace(n_particles=n, max_new_tokens=n_tokens,
                                     proposal="uniform_support", weight_mode="ratio")
    decoder = SMCDecoder(table_backend, spec, record_snapshots=False)
    out = decoder.generate([0], seed=0)

    empirical = _weighted_distribution(out, n_tokens)
    exact = table_backend.sequence_probabilities(n_tokens, start_token=0)

    assert set(exact) == set(empirical)
    max_dev = max(abs(empirical[k] - exact[k]) for k in exact)
    total_variation = 0.5 * sum(abs(empirical[k] - exact[k]) for k in exact)
    assert max_dev < 0.03, f"max deviation {max_dev:.4f} too large"
    assert total_variation < 0.05, f"TV distance {total_variation:.4f} too large"


def test_twisted_target_is_p_times_psi_T_not_a_product_of_all_potentials(table_backend, registry):
    """psi != 1: corrected weights hit p * psi_T; the naive product drifts away."""
    n_tokens, n, gamma = 4, 12000, 1.0
    # resampling is disabled here on purpose: this test isolates the weight algebra. A single
    # resampling event legitimately injects path correlation (tested separately below).
    spec = _two_phase_spec(registry, n_particles=n, max_new_tokens=n_tokens,
                           proposal="uniform_support", weight_mode="ratio", ess_tau=0.01)
    potential = PrefixCountPotential(gamma=gamma)
    decoder = SMCDecoder(table_backend, spec, potential=potential, record_snapshots=False)
    out = decoder.generate([0], seed=1)

    empirical = _weighted_distribution(out, n_tokens)
    base = table_backend.sequence_probabilities(n_tokens, start_token=0)

    corrected = {k: p * math.exp(gamma * sum(1 for t in k if t == 2)) for k, p in base.items()}
    z_corrected = sum(corrected.values())
    corrected = {k: v / z_corrected for k, v in corrected.items()}

    naive = {k: p * math.exp(gamma * sum((i + 1) * (1 if t == 2 else 0) for i, t in enumerate(k)))
             for k, p in base.items()}
    z_naive = sum(naive.values())
    naive = {k: v / z_naive for k, v in naive.items()}

    dev_corrected = max(abs(empirical[k] - corrected[k]) for k in corrected)
    tv_naive = 0.5 * sum(abs(empirical[k] - naive[k]) for k in naive)
    tv_corrected = 0.5 * sum(abs(empirical[k] - corrected[k]) for k in corrected)

    assert dev_corrected < 0.02, f"corrected max deviation {dev_corrected:.4f}"
    assert tv_corrected < 0.05
    # the naive (no denominator) target is measurably different, and the data reject it
    assert tv_naive > 0.08, f"naive target should be far off, TV={tv_naive:.4f}"
    assert tv_naive > 3 * tv_corrected


def test_default_profile_weighted_measure_is_the_declared_p_squared_tilt(table_backend, registry):
    """The literal §2.1 update under a model proposal weights by p, so the weighted measure is p^2.

    This is asserted rather than "fixed": the spec's formula presumes a proposal whose q is
    constant, and the deviation is a property of the configuration, quantified here so no
    downstream table can silently claim target = p.
    """
    n_tokens, n = 4, 9000
    spec = registry.decoding.replace(n_particles=n, max_new_tokens=n_tokens)  # model + likelihood
    decoder = SMCDecoder(table_backend, spec, record_snapshots=False)
    out = decoder.generate([0], seed=4)

    empirical = _weighted_distribution(out, n_tokens)
    base = table_backend.sequence_probabilities(n_tokens, start_token=0)
    squared = {k: p * p for k, p in base.items()}
    z = sum(squared.values())
    squared = {k: v / z for k, v in squared.items()}

    dev_squared = max(abs(empirical[k] - squared[k]) for k in squared)
    tv_from_p = 0.5 * sum(abs(empirical[k] - base[k]) for k in base)
    assert dev_squared < 0.03, f"weighted measure should be p^2, max dev {dev_squared:.4f}"
    assert tv_from_p > 0.15, "the default profile must differ visibly from p, not pretend to be p"


def test_resampling_moves_the_population_toward_the_twisted_target(table_backend, registry):
    """With resampling on, the final population tracks p*psi_T rather than p."""
    n_tokens, n, gamma = 4, 9000, 1.0
    spec = _two_phase_spec(registry, n_particles=n, max_new_tokens=n_tokens,
                           proposal="uniform_support", weight_mode="ratio")
    out = SMCDecoder(table_backend, spec, potential=PrefixCountPotential(gamma=gamma),
                     record_snapshots=False).generate([0], seed=7)
    empirical = _weighted_distribution(out, n_tokens)
    base = table_backend.sequence_probabilities(n_tokens, start_token=0)
    corrected = {k: p * math.exp(gamma * sum(1 for t in k if t == 2)) for k, p in base.items()}
    z = sum(corrected.values())
    corrected = {k: v / z for k, v in corrected.items()}

    tv_target = 0.5 * sum(abs(empirical[k] - corrected[k]) for k in corrected)
    tv_plain = 0.5 * sum(abs(empirical[k] - base[k]) for k in base)
    assert tv_target < tv_plain, f"resampled population should track the twist ({tv_target:.3f} vs {tv_plain:.3f})"
    assert out.diagnostics.trigger_count() >= 0


def test_delta_psi_is_per_particle_not_a_global_scalar():
    potential = PrefixCountPotential(gamma=0.5, token=1)
    seqs = torch.tensor([[0, 1], [0, 0], [1, 1]])
    log_psi_t = potential.log_psi(seqs, step=1)
    log_psi_prev = torch.zeros(3)
    deltas = delta_psi(log_psi_t, log_psi_prev)
    assert deltas.shape == (3,)
    assert deltas[0].item() != pytest.approx(deltas[1].item())
    assert deltas[2].item() > deltas[1].item()
    assert torch.allclose(delta_log_psi(log_psi_t, log_psi_prev), log_psi_t, atol=1e-6)


def test_delta_clip_bounds_the_step_change():
    log_psi_t = torch.tensor([50.0, -50.0, 0.0])
    prev = torch.zeros(3)
    clipped = delta_log_psi(log_psi_t, prev, clip=2.0)
    assert clipped.max().item() == pytest.approx(2.0)
    assert clipped.min().item() == pytest.approx(-2.0)


def test_pool_reorder_moves_the_potential_memory_with_the_particle():
    pool = ParticlePool(4, 3, pad_id=0)
    token = torch.tensor([10, 11, 12, 13])
    pool.append(0, token)
    pool.set_state(torch.zeros(4), torch.zeros(4, dtype=torch.bool),
                   torch.tensor([1.0, 2.0, 3.0, 4.0]))
    order = torch.tensor([2, 2, 0, 3])
    pool.reorder(order)
    assert pool.tokens[:, 0].tolist() == [12, 12, 10, 13]
    assert pool.log_psi_prev.tolist() == [3.0, 3.0, 1.0, 4.0]
    assert pool.survival.tolist() == [1, 0, 2, 1]


def test_identity_potential_is_exactly_one(table_backend, registry):
    from wuding_smc.potential import IdentityPotential

    pot = IdentityPotential()
    seqs = torch.tensor([[0, 1, 2], [2, 2, 2]])
    assert torch.equal(pot.log_psi(seqs, 2), torch.zeros(2))


def test_phase_gate_blocks_twisted_potential_outside_2b(table_backend, registry):
    spec = registry.decoding.replace(n_particles=4, max_new_tokens=2)  # phase 1
    with pytest.raises(ValueError):
        SMCDecoder(table_backend, spec, potential=PrefixCountPotential(), record_snapshots=False)