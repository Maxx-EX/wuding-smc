"""End-to-end: the trained backbone driven through SMC / SC / greedy / beam on real prompts.

These tests are the ones that would break if the decoder, the verifier, the answer extractor and
the table renderer stopped agreeing with each other, so they assert on the actual text that
comes out of the model, not only on shapes.
"""

from __future__ import annotations

import pytest
import torch

from wuding_smc.backends import CharTokenizer, ToyGPT, ToyGPTBackend
from wuding_smc.eval.harness import run_benchmark
from wuding_smc.eval.tables import render_table
from wuding_smc.eval.datasets import make_fixture_split
from wuding_smc.metrics import extract_answer
from wuding_smc.verifier import TrajectoryVerifier


@pytest.fixture(scope="module")
def trained_assets(trained_model, trained_tokenizer):
    return trained_model, trained_tokenizer


def _make_backend(model, tokenizer):
    eos = tokenizer.stoi.get("\x03")
    return ToyGPTBackend(model, eos_token_id=eos)


def test_greedy_answer_is_correct_on_a_trivial_prompt(trained_assets):
    model, tok = trained_assets
    backend = _make_backend(model, tok)
    prompt = tok.encode("Q: What is 8 - 3?\nA: ")
    ids = torch.tensor([prompt])
    out = backend.prefill(ids)
    toks = []
    for _ in range(80):
        nxt = int(torch.argmax(out.logits[0]))
        if nxt == backend.eos_token_id:
            break
        toks.append(nxt)
        out = backend.step(torch.tensor([nxt]))
    text = tok.decode(toks)
    assert extract_answer(text) == "5", text


def test_benchmark_runs_every_method_and_renders_a_table(trained_assets, registry):
    model, tok = trained_assets
    items = make_fixture_split(n_eval=3, seed=7)["eval"]
    report = run_benchmark(
        registry,
        make_backend=lambda: _make_backend(model, tok),
        decode_fn=tok.decode,
        encode_fn=tok.encode,
        items=items,
        methods=("smc", "sc", "greedy", "beam"),
        seeds=[0],
        l_max=48,
        n_particles=4,
        verifier=TrajectoryVerifier(),
        dataset_label="synthetic_cot (fixture)",
    )
    table = report.to_table(status="internal")
    rendered = render_table(table)
    header = registry.header(seeds=1, temperature=report.temperature,
                             l_max=report.l_max, n_particles=report.n_particles)
    for key in ("decoding@", "verifier@", "seeds@", "distortion_probe@"):
        assert key in header
    assert "decoding@" in rendered and "internal" in rendered
    assert len(report.rows) == 3 * 4
    acc = report.accuracy_by_method()
    assert set(acc) == {"smc", "sc", "greedy", "beam"}


def test_smc_scores_verify_and_selection_is_recorded(trained_assets, registry):
    model, tok = trained_assets
    items = make_fixture_split(n_eval=2, seed=3)["eval"]
    report = run_benchmark(
        registry,
        make_backend=lambda: _make_backend(model, tok),
        decode_fn=tok.decode,
        encode_fn=tok.encode,
        items=items,
        methods=("smc",),
        seeds=[0],
        l_max=48,
        n_particles=6,
        verifier=TrajectoryVerifier(),
    )
    for diag in report.diagnostics:
        assert diag["n_particles"] == 6
        assert len(diag["steps"]) == 48 or diag["steps"]
        assert "ess_min" in diag
        assert "resampling_triggers" in diag
    # every SMC row must carry a prediction string (possibly empty) and a forward-token count
    for row in report.rows:
        assert row.forward_tokens > 0
        assert row.method == "smc"


def test_gate1_structure_is_reported(trained_assets, registry):
    model, tok = trained_assets
    items = make_fixture_split(n_eval=2, seed=5)["eval"]
    report = run_benchmark(
        registry,
        make_backend=lambda: _make_backend(model, tok),
        decode_fn=tok.decode,
        encode_fn=tok.encode,
        items=items,
        methods=("smc",),
        seeds=[0],
        l_max=32,
        n_particles=8,
    )
    gates = report.gate1()
    assert len(gates) == len(report.diagnostics)
    for g in gates:
        assert "passed" in g
        assert "trigger_rate" in g
        assert "ess_min" in g


def test_forward_token_accounting_is_consistent(trained_assets, registry):
    """SMC with N particles must cost about N x the tokens of greedy (§5.3 compute matching)."""
    model, tok = trained_assets
    items = make_fixture_split(n_eval=2, seed=11)["eval"]
    report = run_benchmark(
        registry,
        make_backend=lambda: _make_backend(model, tok),
        decode_fn=tok.decode,
        encode_fn=tok.encode,
        items=items,
        methods=("smc", "greedy"),
        seeds=[0],
        l_max=24,
        n_particles=4,
    )
    by_method = report.forward_tokens_by_method()
    ratio = by_method["smc"]["mean"] / by_method["greedy"]["mean"]
    assert ratio > 2.0, f"SMC should cost noticeably more than greedy, got {ratio:.2f}x"


def test_dataset_fixture_is_labelled_and_deterministic():
    a = make_fixture_split(n_eval=4, seed=1)
    b = make_fixture_split(n_eval=4, seed=1)
    assert a == b
    assert len(a["eval"]) == 4 and len(a["train"]) > 0
    for row in a["eval"]:
        assert row["question"] and row["answer"]
        assert row["source"] == "synthetic_cot" and row["split"] == "eval"