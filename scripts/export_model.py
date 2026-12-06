#!/usr/bin/env python3
"""Export a trained checkpoint to the three formats this project ships.

    python3 scripts/export_model.py --model checkpoints/tiny_hf_cpu --out dist --format all

  safetensors : one merged weight file (`<name>.safetensors`). The HF directory is already this
                format; the export exists so a QLoRA adapter can be *merged* into a single file
                without shipping peft at load time.
  gguf        : llama.cpp's container (`<name>.gguf`), written directly from the state dict with
                Qwen2 tensor names and BPE tokenizer metadata.
  wsmc        : this project's bundle (`<name>.wsmc`) — safetensors weights + config + tokenizer
                + the recorded prompt fingerprint, hash-verified as one file (see wuding_smc.bundle).

Every export is read back and checked before it is reported as written: `safetensors` reloads the
file and compares tensors, `gguf` re-opens the archive and compares metadata and one tensor,
`wsmc` runs the full manifest verification. An export that cannot be read back is a failed export.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GGUF_ARCH = "qwen2"


def load_state_dict(model_dir: Path):
    """Return (state_dict, config dict, tokenizer dir path), merging a peft adapter if present."""
    from safetensors.torch import load_file

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights = model_dir / "model.safetensors"

    if (model_dir / "adapter_config.json").exists():
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        adapter_cfg = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
        base = adapter_cfg.get("base_model_name_or_path")
        if not base:
            raise SystemExit("adapter_config.json has no base_model_name_or_path")
        print(f"merging adapter into base {base}")
        model = AutoModelForCausalLM.from_pretrained(base)
        model = PeftModel.from_pretrained(model, str(model_dir)).merge_and_unload()
        return dict(model.state_dict()), cfg, model_dir

    if not weights.exists():
        raise SystemExit(f"{weights} not found — train with merge enabled (the default)")
    return load_file(str(weights)), cfg, model_dir


# -- safetensors --------------------------------------------------------------------------
def export_safetensors(state: dict, out: Path) -> Path:
    from safetensors.torch import load_file, save_file

    out = out.with_suffix(".safetensors")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(out))

    back = load_file(str(out))
    if set(back) != set(state):
        raise SystemExit("safetensors round-trip lost tensors")
    for k, v in state.items():
        if not back[k].equal(v):
            raise SystemExit(f"safetensors round-trip differs at {k}")
    return out


# -- gguf ---------------------------------------------------------------------------------
GGUF_TENSOR_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}
GGUF_LAYER_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.q_proj.bias": "attn_q.bias",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.k_proj.bias": "attn_k.bias",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.v_proj.bias": "attn_v.bias",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def gguf_names(state: dict) -> dict[str, str]:
    names: dict[str, str] = {}
    for key in state:
        if key in GGUF_TENSOR_MAP:
            names[key] = GGUF_TENSOR_MAP[key]
            continue
        if key.startswith("model.layers."):
            _, _, idx, rest = key.split(".", 3)
            if rest in GGUF_LAYER_MAP:
                names[key] = f"blk.{idx}.{GGUF_LAYER_MAP[rest]}"
    return names


def export_gguf(state: dict, cfg: dict, tokenizer_dir: Path, out: Path, name: str) -> Path:
    try:
        import gguf
    except Exception:
        raise SystemExit("gguf is required: pip install gguf")

    import numpy as np

    out = out.with_suffix(".gguf")
    out.parent.mkdir(parents=True, exist_ok=True)

    mapping = gguf_names(state)
    unmapped = sorted(set(state) - set(mapping))
    if unmapped:
        raise SystemExit(f"unmapped tensors for GGUF: {unmapped[:5]}")

    tok_json = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model_part = tok_json["model"]
    vocab: dict[str, int] = model_part["vocab"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in model_part.get("merges", [])]
    tokens = [None] * len(vocab)
    for token, idx in vocab.items():
        tokens[idx] = token
    tok_cfg = json.loads((tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    writer = gguf.GGUFWriter(str(out), GGUF_ARCH)
    writer.add_name(name)
    writer.add_context_length(int(cfg.get("max_position_embeddings", 512)))
    writer.add_embedding_length(int(cfg["hidden_size"]))
    writer.add_block_count(int(cfg["num_hidden_layers"]))
    writer.add_feed_forward_length(int(cfg["intermediate_size"]))
    writer.add_head_count(int(cfg["num_attention_heads"]))
    writer.add_head_count_kv(int(cfg.get("num_key_value_heads", cfg["num_attention_heads"])))
    writer.add_layer_norm_rms_eps(float(cfg.get("rms_norm_eps", 1e-6)))
    writer.add_rope_freq_base(float(cfg.get("rope_theta", 10000.0)))
    writer.add_file_type(0)  # F32: we do not quantize here; llama.cpp can quantize on conversion

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_merges(merges)
    special = {"<|im_end|>": 3, "<|im_start|>": 3, "<|endoftext|>": 3}
    writer.add_token_types([special.get(t, 1) for t in tokens])
    if tok_cfg.get("chat_template"):
        writer.add_chat_template(tok_cfg["chat_template"])
    eos_id = tok_cfg.get("eos_token_id")
    if eos_id is None:
        eos_tok = tok_cfg.get("eos_token")
        eos_id = vocab.get(eos_tok) if isinstance(eos_tok, str) else None
    if eos_id is not None:
        writer.add_eos_token_id(int(eos_id))
    bos_tok = tok_cfg.get("bos_token")
    if isinstance(bos_tok, str) and bos_tok in vocab:
        writer.add_bos_token_id(vocab[bos_tok])
    pad_tok = tok_cfg.get("pad_token")
    if isinstance(pad_tok, str) and pad_tok in vocab:
        writer.add_pad_token_id(vocab[pad_tok])

    for key, tensor in state.items():
        arr = tensor.detach().to("cpu").float().numpy()
        writer.add_tensor(mapping[key], np.ascontiguousarray(arr))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # read back
    reader = gguf.GGUFReader(str(out))
    fields = {f.name for f in reader.fields.values()}
    for required in ("general.architecture", "qwen2.block_count", "tokenizer.ggml.tokens"):
        if required not in fields:
            raise SystemExit(f"gguf read-back missing {required}")
    if len(reader.tensors) != len(state):
        raise SystemExit(f"gguf read-back has {len(reader.tensors)} tensors, expected {len(state)}")
    probe = mapping["model.embed_tokens.weight"] if "model.embed_tokens.weight" in mapping else next(iter(mapping.values()))
    t = next(t for t in reader.tensors if t.name == probe)
    src = state[[k for k, v in mapping.items() if v == probe][0]].detach().cpu().float().flatten()
    got = t.data.reshape(-1)
    if len(got) != len(src):
        raise SystemExit("gguf probe tensor length mismatch")
    import numpy as np

    if not np.allclose(got[: min(64, len(got))], src.numpy()[: min(64, len(got))], atol=1e-6):
        raise SystemExit("gguf probe tensor values mismatch")
    return out


# -- wsmc ---------------------------------------------------------------------------------
def export_wsmc(model_dir: Path, out: Path, name: str, cfg: dict, state: dict) -> Path:
    from wuding_smc.bundle import describe, save_bundle

    # A bundle must be self-contained, so the merged weights are materialised first.
    stage = out.parent / f".stage-{name}"
    stage.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in state.items()}, str(stage / "model.safetensors"))
    for member in ("config.json", "generation_config.json", "tokenizer.json",
                   "tokenizer_config.json", "chat_template.jinja", "prompt_format.json",
                   "train_report.json"):
        src = model_dir / member
        if src.exists():
            shutil.copy2(src, stage / member)

    path = save_bundle(stage, out.with_suffix(".wsmc"),
                       notes={"parameters": int(sum(v.numel() for v in state.values()))})
    print(f"   {describe(path)}")
    shutil.rmtree(stage, ignore_errors=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/tiny_hf_cpu")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--name", default=None, help="output stem (default: the checkpoint dir name)")
    ap.add_argument("--format", default="all", choices=("safetensors", "gguf", "wsmc", "all"))
    args = ap.parse_args()

    model_dir = Path(args.model)
    if not model_dir.exists():
        raise SystemExit(f"checkpoint not found: {model_dir}")
    name = args.name or model_dir.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    state, cfg, tok_dir = load_state_dict(model_dir)
    params = sum(v.numel() for v in state.values())
    print(f"source: {model_dir} · {len(state)} tensors · {params:,} parameters · {cfg.get('model_type')}")

    formats = ("safetensors", "gguf", "wsmc") if args.format == "all" else (args.format,)
    results = {}
    for fmt in formats:
        print(f"-- {fmt}")
        if fmt == "safetensors":
            results[fmt] = export_safetensors(state, out / name)
        elif fmt == "gguf":
            results[fmt] = export_gguf(state, cfg, tok_dir, out / name, name)
        else:
            results[fmt] = export_wsmc(model_dir, out / name, name, cfg, state)
        p = results[fmt]
        print(f"   {p} ({p.stat().st_size / 1e6:.2f} MB)")

    (out / f"{name}.export.json").write_text(json.dumps(
        {k: {"path": str(v), "bytes": v.stat().st_size} for k, v in results.items()},
        indent=2,
    ), encoding="utf-8")
    print("export manifest written:", out / f"{name}.export.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())