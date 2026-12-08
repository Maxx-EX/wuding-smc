# Wuding-SMC — common tasks. `make help` for the short list.
#
# Everything except `install-hf`, `train-hf` and `eval-hf` runs on CPU in a few minutes.

PY ?= python3
ITEMS ?= 24
SEEDS ?= 3
PARTICLES ?= 8
LMAX ?= 64

.PHONY: help oneclick install install-hf test demo phase1 gates check-data verify package clean train-toy train-hf eval-hf train-tiny eval-tiny export

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

oneclick:  ## everything from a fresh clone: deps -> tests -> demo -> grid -> gates -> package
	$(PY) run.py

install:  ## core dependencies (CPU)
	$(PY) -m pip install -r requirements.txt

install-hf:  ## + transformers / peft / bitsandbytes / accelerate
	$(PY) -m pip install -r requirements-hf.txt

test:  ## full suite (HF adapter tests auto-skip without transformers)
	$(PY) -m pytest tests -q

demo:  ## one prompt through SMC with particle-level diagnostics
	$(PY) scripts/smoke_demo.py

phase1:  ## baseline grid on the synthetic fixture
	$(PY) scripts/run_phase1.py --items $(ITEMS) --seeds $(SEEDS) \
		--particles $(PARTICLES) --max-new-tokens $(LMAX)

gates:  ## evaluate the four §12.5 gates against results/phase1.json
	$(PY) scripts/run_gates.py

check-data:  ## validate a training file before spending GPU hours
	$(PY) scripts/check_training_data.py

verify: test demo phase1 gates  ## the full local verification chain

package:  ## zip + manifest + wheel, then verified in a clean-room extract
	python3 scripts/package.py

train-tiny:  ## CPU smoke of the full training path: tokenizer -> fine-tune -> merge -> save
	$(PY) scripts/make_tiny_hf_fixture.py --out checkpoints/tiny_tok
	$(PY) training/train_hf_qlora.py --model checkpoints/tiny_tok --from-scratch qwen2 \
		--tiny-hidden 128 --tiny-layers 4 --data data/cot_train.jsonl --out checkpoints/tiny_hf_cpu \
		--steps 1600 --batch-size 24 --grad-accum 1 --lr 3e-3 --max-len 192 --mode full \
		--limit-rows 1200 --probe-every 200 --seed 11 --verify-save

export:  ## safetensors + gguf + .wsmc bundle from a trained checkpoint
	$(PY) scripts/export_model.py --model checkpoints/tiny_hf_cpu --out dist --format all

eval-tiny:  ## decode the CPU-trained checkpoint through SMC (no GPU, no download)
	$(PY) scripts/run_phase1.py --backend hf --model-id checkpoints/tiny_hf_cpu \
		--dataset jsonl --data-path data/cot_eval.jsonl --limit 24 --items 24 --seeds 1 \
		--max-new-tokens 48 \
		--out results/phase1_hf.md --json results/phase1_hf.json

train-toy:  ## retrain the reference backbone (~140 s on 2 vCPU)
	$(PY) training/train_toy_gpt.py --steps 900 --batch-size 32 --n-layer 4 --n-head 4 \
		--n-embd 128 --examples 2400 --out checkpoints/toy_cot

train-hf:  ## QLoRA a real backbone (needs GPU + requirements-hf.txt)
	$(PY) training/train_hf_qlora.py --model Qwen/Qwen2.5-1.5B-Instruct \
		--data data/cot_train.jsonl --out checkpoints/qwen25_1p5b_cot

eval-hf:  ## evaluate a trained adapter through the same harness
	$(PY) scripts/run_phase1.py --backend hf --model-id checkpoints/qwen25_1p5b_cot \
		--dataset gsm8k --limit 200 --seeds 3

clean:
	rm -rf .pytest_cache **/__pycache__ results/*.tmp