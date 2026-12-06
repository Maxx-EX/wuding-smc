"""HF adapter mechanics, exercised on a randomly-initialised tiny Qwen2 — no downloads, no GPU.

The adapter is the only component that has to survive a real `transformers` cache object, and its
failure mode (cache aliasing after particle duplication) is silent: every particle keeps its own
weights but reads someone else's context, so the run looks fine and the distribution is wrong.
These tests compare against full recomputation, which is the only ground truth available.

Skipped automatically when `transformers` is absent (the framework itself has no such dependency).
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers", reason="HF adapter tests need transformers")

from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from wuding_smc.backends import HFBackend  # noqa: E402
from wuding_smc.decoder import SMCDecoder  # noqa: E402


class StubTokenizer:
    """Minimal tokenizer: enough surface for the adapter, deterministic and dependency-free."""

    pad_token_id = None
    eos_token_id = 2
    eos_token = "</s>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [5 + (ord(c) % 100) for c in text]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(33 + (int(i) % 60)) for i in ids)

    def apply_chat_template(self, messages, add_generation_prompt: bool = True,
                            return_tensors=None):
        assert isinstance(messages, list) and messages
        ids = [1]
        for msg in messages:
            ids += self.encode(msg["content"])
            ids.append(2)
        if add_generation_prompt:
            ids.append(3)
        return ids


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    return model


@pytest.fixture()
def backend(tiny_model):
    return HFBackend("tiny-qwen2", device="cpu", dtype="float32",
                     model=tiny_model, tokenizer=StubTokenizer(), output_hidden_states=True)


def _full_logits(model, ids):
    with torch.inference_mode():
        return model(input_ids=torch.as_tensor(ids).unsqueeze(0)).logits[:, -1]


def test_prefill_matches_a_plain_forward(backend, tiny_model):
    ids = [5, 9, 17, 23]
    out = backend.prefill(torch.tensor([ids]))
    assert out.logits.shape == (1, tiny_model.config.vocab_size)
    assert out.hidden is not None and out.hidden.shape == (1, tiny_model.config.hidden_size)
    assert torch.allclose(out.logits.float(), _full_logits(tiny_model, ids), atol=1e-5)


def test_incremental_step_matches_full_recompute(backend, tiny_model):
    """The KV invariant: cached continuation must equal recomputing the whole prefix."""
    ids = [5, 9, 17, 23, 31]
    backend.prefill(torch.tensor([ids[:4]]))
    stepped = backend.step(torch.tensor([ids[4]]))
    assert torch.allclose(stepped.logits.float(), _full_logits(tiny_model, ids), atol=1e-5)


def test_step_before_prefill_raises(backend):
    with pytest.raises(RuntimeError, match="prefill"):
        backend.step(torch.tensor([5]))


def test_reorder_duplicates_particle_state(backend, tiny_model):
    """A duplicated particle must behave exactly like its ancestor — this is the resampling contract."""
    prompt = [5, 9, 17]
    backend.prefill(torch.tensor([prompt]))            # batch of 1
    backend.reorder(torch.tensor([0, 0, 0, 0]))        # four children of particle 0
    dup = backend.step(torch.tensor([23, 23, 23, 23]))

    single = HFBackend("tiny-qwen2", device="cpu", dtype="float32",
                       model=tiny_model, tokenizer=StubTokenizer())
    single.prefill(torch.tensor([prompt]))
    ref = single.step(torch.tensor([23]))

    for row in range(4):
        assert torch.allclose(dup.logits[row].float(), ref.logits[0].float(), atol=1e-5), \
            f"row {row} diverged — cache was not duplicated correctly"


def test_reorder_keeps_distinct_particles_distinct(backend):
    backend.prefill(torch.tensor([[5, 9, 17], [60, 61, 62]]))
    out = backend.step(torch.tensor([23, 23]))
    assert not torch.allclose(out.logits[0].float(), out.logits[1].float(), atol=1e-4)


def test_reorder_with_a_permutation(backend, tiny_model):
    backend.prefill(torch.tensor([[5, 9], [60, 61]]))
    backend.reorder(torch.tensor([1, 0]))
    swapped = backend.step(torch.tensor([23, 23])).logits

    ref = HFBackend("tiny-qwen2", device="cpu", dtype="float32",
                    model=tiny_model, tokenizer=StubTokenizer())
    ref.prefill(torch.tensor([[60, 61]]))
    first = ref.step(torch.tensor([23])).logits
    assert torch.allclose(swapped[0].float(), first[0].float(), atol=1e-5)


def test_truncate_shortens_the_cache(backend):
    backend.prefill(torch.tensor([[5, 9, 17, 23]]))
    assert backend.cache_len() == 4
    backend.truncate(2)
    assert backend.cache_len() == 2
    out = backend.step(torch.tensor([31]))
    assert out.logits.shape[0] == 1


def test_kv_bytes_scales_with_the_particle_batch(backend, tiny_model):
    backend.prefill(torch.tensor([[5, 9, 17]]).repeat(4, 1))
    four = backend.kv_bytes()
    assert four > 0

    single = HFBackend("tiny-qwen2", device="cpu", dtype="float32",
                       model=tiny_model, tokenizer=StubTokenizer())
    single.prefill(torch.tensor([[5, 9, 17]]))
    assert single.kv_bytes() * 4 == four

    # and the analytic §6.1 formula must agree with what the library actually allocated
    cfg = tiny_model.config
    expected = (cfg.num_hidden_layers * 2 * 4 * cfg.num_key_value_heads * 16 * 3
                * torch.tensor(0.0).element_size())
    assert abs(four - expected) / expected < 0.05


def test_clone_is_cheap_and_independent(backend):
    backend.prefill(torch.tensor([[5, 9]]))
    twin = backend.clone()
    assert twin._cache is None
    assert twin.cache_len() == 0
    assert twin.model is backend.model          # same weights, no copy
    twin.prefill(torch.tensor([[5, 9]]))
    assert backend.cache_len() == 2 and twin.cache_len() == 2
    assert torch.allclose(backend._cache.layers[0].keys, twin._cache.layers[0].keys, atol=1e-6)


def test_format_prompt_uses_the_chat_template(backend):
    ids = backend.format_prompt("hi there")
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert ids[0] == 1 and ids[-1] == 3          # stub: BOS … generation prompt


def test_unsupported_cache_type_raises_with_guidance(backend):
    class Weird:
        pass

    backend._cache = Weird()
    with pytest.raises(RuntimeError, match="particle duplication"):
        backend.reorder(torch.tensor([0]))


def test_smc_decoder_runs_on_a_real_transformers_model(backend, registry):
    """Integration: the decoder's resample-and-reorder loop over a genuine HF cache."""
    spec = registry.decoding.replace(n_particles=3, max_new_tokens=6, temperature=1.0)
    decoder = SMCDecoder(backend, spec, decode_fn=backend.decode, record_snapshots=False)
    out = decoder.generate([5, 9, 17], seed=0)

    assert out.n_particles == 3
    assert out.particle_tokens.shape[0] == 3
    assert out.particle_tokens.shape[1] == 6
    assert torch.isfinite(out.log_weights).all()
    probs = torch.softmax(out.log_weights.float(), dim=-1)
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert all(isinstance(t, str) for t in out.particle_texts(backend.decode))

def test_incremental_decode_matches_generate_with_an_attention_mask(backend, tiny_model):
    """`transformers.generate()` is a second implementation of the same decoding; keep them equal.

    This test exists because they are *not* always equal. On transformers 5.26, `generate(input_ids)`
    without an `attention_mask` produced a different continuation than prefill-plus-step on the same
    weights (a real checkpoint answered `4 - 2` as `5`), and an evaluation run built on it reported 8 %
    where the framework reported 96 %. With the mask passed, the two paths agree; the assertion below
    fails the day that stops being true, before an evaluation number goes out.
    """
    ids = [5, 9, 17, 23, 11]
    steps = 6

    # path 1: what the framework does
    logits = backend.prefill(torch.tensor([ids]))
    picked: list[int] = []
    for _ in range(steps):
        tok = int(torch.argmax(logits.logits.flatten()))
        picked.append(tok)
        logits = backend.step(torch.tensor([tok]))

    # path 2: `generate`, with the mask it needs
    x = torch.tensor([ids])
    with torch.inference_mode():
        out = tiny_model.generate(x, attention_mask=torch.ones_like(x),
                                  max_new_tokens=steps, do_sample=False,
                                  pad_token_id=StubTokenizer.eos_token_id)
    assert picked == out[0][len(ids):].tolist()
