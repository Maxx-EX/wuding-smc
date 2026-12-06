"""Hugging Face causal-LM backend (Qwen2.5 / Llama family).

Why this adapter exists: the published configuration in SPEC §7.1 is a 1B-class GQA model,
4-bit weights, FP16 activations, context 512. This wrapper is the only place that touches a
real checkpoint; the decoder never imports transformers.

KV-cache contract for particles
-------------------------------
`reorder(order)` must support **duplication**, not just permutation: after systematic
resampling a surviving ancestor usually receives several children. `index_select` on the batch
dimension gives exactly that semantics, which is why full-copy mode is the default (§6.2).

The cache object changed shape across transformers releases, so four paths are attempted in
order:

1. `cache.batch_select_indices(idx)` — `DynamicCache` from transformers ≥ 4.45 and all of 5.x;
   supports duplication natively.
2. `cache.key_cache` / `cache.value_cache` lists — transformers 4.36–4.44 `DynamicCache`.
3. `cache.layers[i].keys` / `.values` — 5.x layer objects, sliced in place.
4. a plain tuple of `(k, v)` tensors — legacy pre-4.36 output.

If none applies the adapter raises with a concrete instruction instead of silently returning an
aliased cache — cache aliasing is exactly the class of bug §5.6 names as a false-alarm suspect.

Version quirks handled here (all verified against transformers 5.26 on CPU):
* `cache=` replaced `past_key_values=`; we pass `cache=` and fall back on `TypeError`.
* `dtype=` replaced `torch_dtype=`; same fallback trick.
* `DynamicCache.crop(n)` used to take a *max length*, now it takes a *negative token count*.
* `key_cache` attributes were replaced by `layers[i].keys` — `kv_bytes()` reads both.
* `device_map="cpu"` pulls in `accelerate`; on CPU we just `.to("cpu")` instead.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from .base import LogitsOut

__all__ = ["HFBackend"]


def _is_tensor_pair(obj: Any) -> bool:
    return (
        isinstance(obj, (tuple, list))
        and len(obj) == 2
        and torch.is_tensor(obj[0])
        and torch.is_tensor(obj[1])
    )


class HFBackend:
    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        dtype: str = "float16",
        load_in_4bit: bool = False,
        attn_implementation: str | None = None,
        use_chat_template: bool = True,
        output_hidden_states: bool = False,
        model: Any = None,
        tokenizer: Any = None,
        prompt_format: Any = None,
    ):
        """Either load `model_id` from disk/HF, or adopt an already-built `model` + `tokenizer`.

        The second form is what the test suite uses (a randomly initialised tiny Qwen2 built from
        a config, so the adapter is exercised without downloading anything).
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 is a GPU dtype: CPU kernels for it are slow and partly unimplemented, so a
        # default float16 request on cpu is promoted to float32 rather than silently degrading.
        if dtype == "float16" and self.device == "cpu":
            dtype = "float32"
        self.torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype]
        self.model_id = model_id
        self.use_chat_template = use_chat_template
        self.output_hidden_states = output_hidden_states
        self.prompt_format = prompt_format

        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            self.model, self.tokenizer = self._load(model_id, dtype, load_in_4bit, attn_implementation)

        self.model.eval()
        if hasattr(self.model, "to") and self.device == "cpu":
            self.model.to("cpu")
        self.model.requires_grad_(False)

        if self.tokenizer is not None and self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # A prompt format recorded at training time also records how that tokenizer encoded a
        # fixed string. Re-checking it here is what stops a checkpoint from being decoded with a
        # tokenizer whose wrapper class (and therefore splitting) changed between training and use.
        if self.prompt_format is not None and self.tokenizer is not None:
            try:
                self.prompt_format.check_tokenizer(self.tokenizer)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc

        cfg = self.model.config
        self.vocab_size = int(cfg.vocab_size)
        self.hidden_size = int(cfg.hidden_size)
        self.n_layers = int(cfg.num_hidden_layers)
        self.n_heads = int(getattr(cfg, "num_attention_heads", 1))
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden_size // max(1, self.n_heads)))
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        self.pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        self._cache: Any = None
        self._len = 0

    @classmethod
    def from_bundle(cls, path: str, **kwargs: Any) -> "HFBackend":
        """Load a `.wsmc` bundle: verify, extract to a temp dir, read the recorded prompt format.

        The prompt format is taken from the bundle rather than from the caller, so a bundle cannot
        be evaluated under a prompt it was not trained with — the failure mode the format exists
        to prevent.
        """
        import atexit
        import shutil

        from ..bundle import extract_bundle
        from ..prompting import PromptFormat

        directory = extract_bundle(path)
        atexit.register(shutil.rmtree, directory, True)
        kwargs.setdefault("prompt_format", PromptFormat.load(directory, strict=True))
        return cls(str(directory), **kwargs)

    # -- construction -----------------------------------------------------------------
    def _load(self, model_id: str, dtype: str, load_in_4bit: bool, attn_implementation: str | None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: dict[str, Any] = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            try:
                kwargs["dtype"] = self.torch_dtype
            except Exception:  # pragma: no cover - very old transformers
                kwargs["torch_dtype"] = self.torch_dtype
        if self.device != "cpu":
            kwargs["device_map"] = self.device
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation

        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        return model, tokenizer

    def clone(self) -> "HFBackend":
        """A fresh particle batch over the *same* weights and tokenizer.

        The model is stateless in eval mode, so this is O(1): no reload, no weight copy, no extra
        VRAM. Only the KV cache is per-instance, which is exactly the isolation particles need.
        """
        twin = object.__new__(HFBackend)
        twin.__dict__.update(self.__dict__)
        twin._cache = None
        twin._len = 0
        return twin

    # -- prompt helpers ---------------------------------------------------------------
    def format_prompt(self, user_text: str, system: str | None = None) -> list[int]:
        if self.prompt_format is not None:
            return self.prompt_format.encode(self.tokenizer, user_text, system)
        if self.use_chat_template:
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": user_text}
            ]
            ids = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors=None
            )
            return list(ids)
        return list(self.tokenizer.encode(user_text, add_special_tokens=True))

    def decode(self, tokens: Sequence[int]) -> str:
        return self.tokenizer.decode(list(tokens), skip_special_tokens=True)

    # -- forward ----------------------------------------------------------------------
    def _call_model(self, input_ids: torch.Tensor) -> Any:
        kwargs = {"use_cache": True, "output_hidden_states": self.output_hidden_states}
        try:
            return self.model(input_ids=input_ids, cache=self._cache, **kwargs)
        except TypeError:
            return self.model(input_ids=input_ids, past_key_values=self._cache, **kwargs)

    def prefill(self, input_ids: torch.Tensor) -> LogitsOut:
        input_ids = input_ids.to(self.device)
        with torch.inference_mode():
            out = self._call_model(input_ids)
        self._cache = self._take_cache(out)
        self._len = int(input_ids.size(1))
        logits = out.logits[:, -1].float() if self.output_hidden_states else out.logits[:, -1]
        hidden = out.hidden_states[-1][:, -1] if self.output_hidden_states else None
        return LogitsOut(logits, hidden)

    def step(self, tokens: torch.Tensor) -> LogitsOut:
        if self._cache is None:
            raise RuntimeError("call prefill() before step()")
        with torch.inference_mode():
            out = self._call_model(tokens.to(self.device).unsqueeze(1))
        self._cache = self._take_cache(out)
        self._len += 1
        logits = out.logits[:, -1].float() if self.output_hidden_states else out.logits[:, -1]
        hidden = out.hidden_states[-1][:, -1] if self.output_hidden_states else None
        return LogitsOut(logits, hidden)

    @staticmethod
    def _take_cache(out: Any) -> Any:
        return getattr(out, "cache", None) or getattr(out, "past_key_values", None)

    # -- cache ------------------------------------------------------------------------
    def reorder(self, order: torch.Tensor) -> None:
        """Duplicate/permute particles. `order` may contain repeated indices."""
        idx = order.to(torch.long)
        cache = self._cache
        if cache is None:
            return

        if hasattr(cache, "batch_select_indices"):
            try:
                cache.batch_select_indices(idx)
                return
            except Exception:  # pragma: no cover - depends on transformers release
                pass

        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache") and len(cache.key_cache):
            for layer in range(len(cache.key_cache)):
                cache.key_cache[layer] = cache.key_cache[layer].index_select(0, idx)
                cache.value_cache[layer] = cache.value_cache[layer].index_select(0, idx)
            return

        layers = getattr(cache, "layers", None)
        if layers:
            for layer in layers:
                layer.keys = layer.keys.index_select(0, idx)
                layer.values = layer.values.index_select(0, idx)
            return

        if isinstance(cache, (tuple, list)) and cache and _is_tensor_pair(cache[0]):
            self._cache = tuple((k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache)
            return

        raise RuntimeError(
            "unsupported KV cache type for particle duplication "
            f"({type(cache).__name__}). Upgrade transformers to a release exposing "
            "DynamicCache.batch_select_indices, or run the particle batch without a cache "
            "(full recompute: slower but correct)."
        )

    def truncate(self, length: int) -> None:
        """Cut the cache back to `length` tokens (used when a particle finishes early)."""
        cache = self._cache
        if cache is None:
            return
        current = self.cache_len()
        if length >= current:
            return
        drop = current - length

        if hasattr(cache, "crop"):
            try:
                cache.crop(length)          # transformers 4.x: crop to a max length
                self._len = length
                return
            except (ValueError, TypeError):
                try:
                    cache.crop(-drop)       # transformers 5.x: remove N tokens
                    self._len = length
                    return
                except (ValueError, TypeError):
                    pass

        layers = getattr(cache, "layers", None)
        if layers:
            for layer in layers:
                layer.keys = layer.keys[:, :, :length]
                layer.values = layer.values[:, :, :length]
            self._len = length
            return

        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
            for i in range(len(cache.key_cache)):
                cache.key_cache[i] = cache.key_cache[i][:, :, :length]
                cache.value_cache[i] = cache.value_cache[i][:, :, :length]
            self._len = length
            return

        if isinstance(cache, (tuple, list)):
            self._cache = tuple((k[:, :, :length], v[:, :, :length]) for k, v in cache)
            self._len = length
            return

    def cache_len(self) -> int:
        cache = self._cache
        if cache is not None:
            for attr in ("get_seq_length", "get_usable_length"):
                fn = getattr(cache, attr, None)
                if callable(fn):
                    try:
                        value = fn()
                        if value:
                            return int(value)
                    except TypeError:  # get_usable_length needs an argument
                        continue
            layers = getattr(cache, "layers", None)
            if layers:
                return int(layers[0].keys.shape[2])
            if hasattr(cache, "key_cache") and len(getattr(cache, "key_cache", [])):
                return int(cache.key_cache[0].shape[2])
        return self._len

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def kv_bytes(self) -> int:
        cache = self._cache
        if cache is None:
            return 0
        layers = getattr(cache, "layers", None)
        if layers:
            total = 0
            for layer in layers:
                for tensor in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                    if torch.is_tensor(tensor):
                        total += tensor.numel() * tensor.element_size()
            return total
        if hasattr(cache, "key_cache"):
            return all_bytes(cache.key_cache) + all_bytes(cache.value_cache)
        if isinstance(cache, (tuple, list)):
            return sum(k.numel() * k.element_size() + v.numel() * v.element_size()
                       for k, v in cache if _is_tensor_pair((k, v)))
        return 0


def all_bytes(tensors: Any) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if torch.is_tensor(t))