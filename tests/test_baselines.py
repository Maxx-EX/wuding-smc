"""Baselines: greedy, beam, independent sampling, and the N=1 ancestral control."""

from __future__ import annotations

import pytest
import torch

from wuding_smc.baselines import ancestral_n1, beam_search, greedy_decode, sample_once, self_consistency
from wuding_smc.decoder import SMCDecoder


def _factory(backend):
    return lambda: backend.clone()


def test_greedy_is_deterministic_and_matches_argmax(table_backend):
    a = greedy_decode(_factory(table_backend), [0], max_new_tokens=5)
    b = greedy_decode(_factory(table_backend), [0], max_new_tokens=5)
    assert a["tokens"] == b["tokens"]
    assert len(a["tokens"]) == 5

    # manual argmax walk
    backend = table_backend.clone()
    out = backend.prefill(torch.tensor([[0]]))
    logits = out.logits
    manual = []
    for _ in range(5):
        tok = int(torch.argmax(logits, dim=-1)[0])
        manual.append(tok)
        out = backend.step(torch.tensor([tok]))
        logits = out.logits
    assert manual == a["tokens"]


def test_greedy_stops_at_eos(table_backend):
    res = greedy_decode(_factory(table_backend), [0], max_new_tokens=10, eos_token_id=0)
    if res["tokens"]:
        assert res["tokens"][-1] == 0
    assert res["forward_tokens"] <= 11


def test_beam_search_is_deterministic_and_width_aware(table_backend):
    a = beam_search(_factory(table_backend), [0], beam_width=4, max_new_tokens=5)
    b = beam_search(_factory(table_backend), [0], beam_width=4, max_new_tokens=5)
    assert a["tokens"] == b["tokens"]
    assert all(0 <= t < 3 for t in a["tokens"])
    assert a["forward_tokens"] >= 5 * 4


def test_beam_search_prefers_higher_likelihood_paths(table_backend):
    beam = beam_search(_factory(table_backend), [0], beam_width=6, max_new_tokens=6)
    greedy = greedy_decode(_factory(table_backend), [0], max_new_tokens=6)
    assert beam["score"] >= greedy["logprob"] - 1e-6


def test_self_consistency_draws_independent_samples(table_backend):
    res = self_consistency(_factory(table_backend), [0], n_samples=6, max_new_tokens=5, seed=0)
    assert len(res["samples"]) == 6
    assert len(res["answers"]) == 6
    # 6 samples x (1 prompt token + 5 generated tokens)
    assert res["forward_tokens"] == 6 * (1 + 5)
    # token-id only backends emit no parseable answer, so the vote may legitimately be empty
    assert "vote" in res
    assert res["vote"] is None or res["vote"] in res["answers"]


def test_sample_once_respects_the_generator(table_backend):
    from wuding_smc.utils import set_seed

    a = sample_once(_factory(table_backend), [0], max_new_tokens=5, generator=set_seed(3))
    b = sample_once(_factory(table_backend), [0], max_new_tokens=5, generator=set_seed(3))
    assert a["tokens"] == b["tokens"]


def test_ancestral_n1_disables_resampling(sharp_table_backend, registry):
    spec = registry.decoding.replace(n_particles=8, max_new_tokens=10)
    out = ancestral_n1(sharp_table_backend, spec, [0], seed=0)
    assert out.n_particles == 1
    assert out.diagnostics.trigger_count() == 0
    assert out.log_weights.numel() == 1


def test_baseline_and_smc_see_the_same_prompt(table_backend, registry):
    """Sanity: the harness feeds identical token ids to every method."""
    prompt = [0]
    greedy = greedy_decode(_factory(table_backend), prompt, max_new_tokens=4)
    spec = registry.decoding.replace(n_particles=4, max_new_tokens=4)
    smc = SMCDecoder(table_backend, spec, record_snapshots=False).generate(prompt, seed=0)
    assert smc.prompt_tokens == prompt
    assert len(greedy["tokens"]) == smc.particle_tokens.size(1)