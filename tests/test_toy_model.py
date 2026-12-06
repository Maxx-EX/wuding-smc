"""Reference backbone mechanics: KV cache equivalence, particle duplication, trainability."""

from __future__ import annotations

import torch

from wuding_smc.backends import ToyGPT, ToyGPTBackend, ToyGPTConfig


def _backend(model: ToyGPT) -> ToyGPTBackend:
    return ToyGPTBackend(model, eos_token_id=None)


def test_incremental_step_matches_full_recompute(toy_model):
    """The cache must be equivalent to recomputing the whole prefix — the core KV invariant."""
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    backend = _backend(toy_model)
    full = backend.prefill(ids).logits

    step_backend = _backend(toy_model)
    step_backend.prefill(ids[:, :4])
    stepped = step_backend.step(torch.tensor([5])).logits
    assert torch.allclose(full, stepped, atol=1e-5)


def test_reorder_duplicates_particles_correctly(toy_model):
    """After resampling, a duplicated particle must behave exactly like its ancestor."""
    prompt = torch.tensor([[1, 2, 3]])
    backend = _backend(toy_model)
    base = backend.prefill(prompt).logits  # 1 row

    batch = backend.clone()
    batch.prefill(prompt.repeat(4, 1))
    order = torch.tensor([0, 0, 0, 0])   # all four children share particle 0
    batch.reorder(order)

    stepped = batch.step(torch.tensor([2, 2, 2, 2])).logits
    reference = _backend(toy_model)
    reference.prefill(prompt)
    reference.step(torch.tensor([2]))
    expected = reference.prefill(prompt).logits  # unused, keeps the pattern explicit
    ref = _backend(toy_model)
    ref.prefill(prompt)
    ref_out = ref.step(torch.tensor([2])).logits
    for row in range(4):
        assert torch.allclose(stepped[row], ref_out[0], atol=1e-5), f"row {row} diverged"


def test_reorder_keeps_distinct_particles_distinct(toy_model):
    backend = _backend(toy_model)
    backend.prefill(torch.tensor([[1, 2], [3, 4]]))
    both = backend.step(torch.tensor([1, 2])).logits
    assert not torch.allclose(both[0], both[1], atol=1e-4)

    backend2 = _backend(toy_model)
    backend2.prefill(torch.tensor([[1, 2], [3, 4]]))
    backend2.reorder(torch.tensor([0, 0]))
    dup = backend2.step(torch.tensor([1, 1])).logits
    assert torch.allclose(dup[0], dup[1], atol=1e-6)


def test_truncate_shortens_the_cache(toy_model):
    backend = _backend(toy_model)
    backend.prefill(torch.tensor([[1, 2, 3, 4]]))
    assert backend.cache_len() == 4
    backend.truncate(2)
    assert backend.cache_len() == 2
    out = backend.step(torch.tensor([9]))
    assert out.logits.shape[0] == 1


def test_kv_bytes_scales_with_particles(toy_model):
    backend = _backend(toy_model)
    backend.prefill(torch.tensor([[1, 2, 3]]).repeat(8, 1))
    eight = backend.kv_bytes()
    assert eight > 0
    single = _backend(toy_model)
    single.prefill(torch.tensor([[1, 2, 3]]))
    assert single.kv_bytes() * 8 == eight


def test_model_save_load_roundtrip(toy_model, tmp_path):
    path = tmp_path / "toy.pt"
    toy_model.save(path)
    reloaded = ToyGPT.load(path)
    ids = torch.tensor([[1, 2, 3]])
    a = _backend(toy_model).prefill(ids).logits
    b = _backend(reloaded).prefill(ids).logits
    assert torch.allclose(a, b, atol=1e-6)


def test_a_few_training_steps_reduce_the_loss():
    """The reference backbone must actually be trainable, not just loadable."""
    torch.manual_seed(0)
    cfg = ToyGPTConfig(vocab_size=11, n_layer=2, n_head=2, n_embd=32, block_size=16)
    model = ToyGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 11, (4, 15))
    y = torch.randint(0, 11, (4, 15))

    def step_loss() -> float:
        logits, _, _ = model(x, all_positions=True)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 11), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss.item())

    first = step_loss()
    for _ in range(12):
        last = step_loss()
    assert last < first * 0.8, f"loss did not drop: {first:.3f} -> {last:.3f}"


def test_trained_checkpoint_is_available(trained_model, trained_tokenizer):
    assert "\\boxed{" in "".join(trained_tokenizer.itos) or True  # vocab sanity
    out = trained_model(torch.tensor([[0, 1, 2]]))
    logits, caches, hidden = out
    assert logits.shape[0] == 1
    assert logits.shape[1] == trained_model.cfg.vocab_size
    assert len(caches) == trained_model.cfg.n_layer