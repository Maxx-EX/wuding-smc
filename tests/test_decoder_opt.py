"""Optimisations that must not change the answer, and the one that fixed a wrong one.

Two things were wrong with the loop as written:

1. `stream_tokens` recorded `tokens[best_index]` *after* a resample had permuted `tokens`.
   `best_index` indexes the pre-resample frame, so whenever a resample fired the streaming
   output lock was fed another particle's token. The fix captures the token before the reorder.
2. Per step, the loop called `softmax` twice (once for resampling, once for the max-weight
   report), `logsumexp` twice for ESS, and rebuilt `tuple(row.tolist())` for the whole `(N, t)`
   prefix matrix. That is O(N*t) host traffic per step, O(N*t^2) per run.

These tests pin the fix and the invariants the rewrite had to preserve.
"""

from __future__ import annotations

import time

import pytest
import torch
import torch.nn as nn

from wuding_smc import decoder as decoder_mod
from wuding_smc.config import DecodeSpec, StreamingSpec
from wuding_smc.decoder import SMCDecoder
from wuding_smc.resampling import ess_from_logw
from wuding_smc.utils import normalized_weights


class _Out:
    def __init__(self, logits):
        self.logits = logits
        self.hidden = None


class ScriptedBackend:
    """Returns the same logits at every step, so the trace is deterministic.

    Particles are told apart only by the row of `logits` they receive, which is how the test
    controls which particle carries the most weight.
    """

    eos_token_id = None
    pad_token_id = 0

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.orders: list[list[int]] = []

    def prefill(self, input_ids):
        return _Out(self.logits.clone())

    def step(self, tokens):
        return _Out(self.logits.clone())

    def reorder(self, order):
        self.orders.append([int(i) for i in order.tolist()])

    def kv_bytes(self) -> int:
        return 0


# Particle 0 and 1 can never emit token 3; particle 2 can emit nothing else. So any streamed
# token of 3 is unambiguously particle 2's, and any 0/1/2 is one of the other two.
LOGITS = torch.tensor([
    [0.0, 0.0, 0.0, -1e9],   # particle 0: uniform over {0,1,2}
    [0.0, 0.0, 0.0, -1e9],   # particle 1: same
    [-1e9, -1e9, -1e9, 0.0],  # particle 2: token 3 with certainty
])


def _spec(**kw) -> DecodeSpec:
    base = dict(phase="1", n_particles=3, max_new_tokens=1, temperature=1.0,
                top_k=None, top_p=1.0, stop_on_eos=False, ess_tau=0.9,
                resample_method="systematic", weight_mode="likelihood", proposal="model")
    base.update(kw)
    return DecodeSpec(**base)


def test_streamed_token_survives_a_resample(monkeypatch):
    """The token appended to stream_tokens belongs to the max-weight particle, not to slot 0."""
    # Force the permutation that exposes the bug: particle 1 duplicated into slots 0 and 1, and
    # the max-weight particle (2) moved to slot 2. `argmax` is particle 2 under these logits.
    monkeypatch.setattr(decoder_mod, "resample",
                        lambda w, method="systematic", generator=None: torch.tensor([0, 0, 1]))

    # Two steps: a one-step run is terminal at t=0 and resampling is disabled at the last step.
    spec = _spec(max_new_tokens=2, streaming=StreamingSpec(enabled=True))
    backend = ScriptedBackend(LOGITS)
    out = SMCDecoder(backend, spec, record_snapshots=False).generate([0], seed=0)

    assert backend.orders, "the test needs a resample to have fired"
    assert out.diagnostics.steps[0].resampled is True
    assert out.diagnostics.steps[0].best_index == 2
    assert out.diagnostics.stream_tokens[0] == 3, (
        "after the resample, slot 2 holds particle 1's token (0/1/2); recording it instead of "
        "particle 2's token is the ancestor mix-up this test exists to prevent")


def test_ess_uses_the_same_definition_as_the_log_space_helper():
    """ESS = 1/sum(w^2) on normalized weights equals the exp-of-logsumexp form."""
    torch.manual_seed(0)
    for _ in range(20):
        logw = torch.randn(9) * 3
        fast = 1.0 / torch.softmax(logw, dim=0).pow(2).sum()
        assert abs(float(fast) - float(ess_from_logw(logw))) < 1e-4


def test_loop_latency_is_not_dominated_by_bookkeeping(registry, sharp_table_backend):
    """A coarse guard: bookkeeping must stay a small fraction of a step at 32 particles.

    Not a benchmark — a regression fence. The old code did two softmaxes, two logsumexps and a
    full (N, t) host round-trip per step; at 32 x 64 that showed up as milliseconds per step on
    a table backend that costs microseconds.
    """
    spec = registry.decoding.replace(n_particles=32, max_new_tokens=64, ess_tau=0.5)
    started = time.perf_counter()
    out = SMCDecoder(sharp_table_backend, spec, record_snapshots=False).generate([0], seed=4)
    elapsed = time.perf_counter() - started
    per_step_ms = elapsed / max(1, len(out.diagnostics.steps)) * 1000
    assert per_step_ms < 25.0, f"{per_step_ms:.1f} ms/step of bookkeeping at N=32 is too much"


def _fuse_reference(seqs, w):
    """The pre-optimisation implementation, kept here to prove the rewrite is equivalent."""
    max_len = max(len(s) for s in seqs)
    fused = []
    alive = list(range(len(seqs)))
    for pos in range(max_len):
        votes = {}
        for i in alive:
            if pos < len(seqs[i]) and seqs[i][:pos] == fused:
                votes[seqs[i][pos]] = votes.get(seqs[i][pos], 0.0) + float(w[i].item())
        if not votes:
            break
        token = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        fused.append(token)
    return fused


def test_weighted_fusion_is_equivalent_to_the_slow_reference():
    from wuding_smc.router import GenerationRouter

    torch.manual_seed(7)
    for _ in range(200):
        n = int(torch.randint(2, 7, (1,)))
        seqs = [
            [int(t) for t in torch.randint(0, 4, (int(torch.randint(1, 8, (1,))),))]
            for _ in range(n)
        ]
        w = torch.softmax(torch.randn(n), dim=0)
        assert GenerationRouter._fuse(seqs, w) == _fuse_reference(seqs, w)


def test_prob_weighted_sample_survives_a_degenerate_weight_vector():
    from wuding_smc.router import GenerationRouter

    router = GenerationRouter(mode="prob_weighted_sample")
    tokens = torch.tensor([[0, 1], [2, 3]])
    lengths = torch.tensor([2, 2])
    result = router.select(tokens, torch.tensor([float("-inf"), float("-inf")]), lengths)
    assert result.tokens in ([0, 1], [2, 3])
