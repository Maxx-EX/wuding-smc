#!/usr/bin/env bash
# One command on a GPU box: preflight -> train -> evaluate -> export.
#
#   ./train.sh medium                      # 7B 4-bit on 24 GB, the default plan
#   ./train.sh small --data data/my.jsonl  # 1.5B, your own corpus
#   ./train.sh medium --steps 1200         # override any preset value
#   ./train.sh medium --resume             # continue from the newest stepN/
#   ./train.sh --list                      # show the presets and what they assume
#
# Anything after the preset name is passed through to training/train_hf_qlora.py
# verbatim, so the preset is a starting point, never a cage.
set -euo pipefail
cd "$(dirname "$0")"

PRESET=""; PASSTHRU=()

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 && !/^#/ {exit}' "$0"; exit 0 ;;
        --list)
            printf '%sPresets%s (configs/presets/*.yaml)\n' "$(printf '\033[1m')" "$(printf '\033[0m')"
            for f in configs/presets/*.yaml; do
                printf '  %-8s %s\n' "$(basename "$f" .yaml)" "$(sed -n '1s/^# \{0,1\}//p' "$f")"
            done
            exit 0 ;;
        -*) PASSTHRU+=("$1"); shift ;;
        *)
            if [ -z "$PRESET" ]; then PRESET="$1"; else PASSTHRU+=("$1"); fi
            shift ;;
    esac
done

[ -n "$PRESET" ] || { echo "usage: ./train.sh <preset> [flags...]   (--list to see presets)" >&2; exit 2; }
[ -f "configs/presets/${PRESET}.yaml" ] || { echo "no preset ${PRESET} (try --list)" >&2; exit 2; }

DATA="data/cot_train.jsonl"; OUT=""; RESUME=0; LIMIT=""
ARGS=("${PASSTHRU[@]:-}")
for ((i=0; i<${#ARGS[@]}; i++)); do
    case "${ARGS[i]}" in
        --data) DATA="${ARGS[i+1]}" ;;
        --out)  OUT="${ARGS[i+1]}" ;;
        --resume) RESUME=1 ;;
        --steps) STEPS="${ARGS[i+1]}" ;;
    esac
done
[ -n "$OUT" ] || OUT="checkpoints/${PRESET}_cot"

BOLD=""; DIM=""; RED=""; GREEN=""; RESET=""
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GREEN=$'\033[32m'; RESET=$'\033[0m'
fi
mkdir -p logs

say() { printf '%s==>%s %s\n' "$BOLD" "$RESET" "$1"; }
die() { printf '%sFAILED%s %s\n' "$RED" "$RESET" "$1" >&2; exit 1; }

# ---------------------------------------------------------------- 0. machine
say "machine"
python3 - <<'PY'
import sys
print(f"  python {sys.version.split()[0]}")
try:
    import torch
    print(f"  torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"  gpu  {torch.cuda.get_device_name(0)}  cc={'.'.join(map(str, torch.cuda.get_device_capability()))}"
              f"  vram {total/2**30:.1f} GB (free {free/2**30:.1f})")
        print(f"  bf16={torch.cuda.is_bf16_supported()}")
except Exception as exc:
    print(f"  torch missing or broken: {exc}")
PY

# ---------------------------------------------------------------- 1. preflight
say "preflight: $DATA"
python3 scripts/check_training_data.py --data "$DATA" \
    --model "$(grep -m1 '^model:' "configs/presets/${PRESET}.yaml" | cut -d: -f2- | sed 's/^ / /' | xargs)" \
    --max-len "$(grep -m1 '^max-len:' "configs/presets/${PRESET}.yaml" | cut -d: -f2 | xargs)" \
    2>&1 | tee logs/preflight.log | tail -18
grep -qi "truncat.*100\|FAIL" logs/preflight.log && die "preflight flagged the corpus (see logs/preflight.log)"

# ---------------------------------------------------------------- 2. train
TRAIN_ARGS=(--preset "$PRESET" --data "$DATA" --out "$OUT")
if [ "$RESUME" = 1 ]; then
    LAST="$(ls -d "$OUT"/step* 2>/dev/null | sort -V | tail -1 || true)"
    [ -n "$LAST" ] || die "--resume: no stepN/ under $OUT"
    TRAIN_ARGS+=(--resume-from "$LAST")
    say "resuming from $LAST"
fi
# Drop the flags this script already consumed *and their values*; everything else goes through.
N=${#PASSTHRU[@]}
for ((i=0; i<N; i++)); do
    case "${PASSTHRU[i]}" in
        --data|--out) i=$((i+1)) ;;
        --resume) ;;
        *) TRAIN_ARGS+=("${PASSTHRU[i]}") ;;
    esac
done

say "train -> $OUT"
say "command: python3 training/train_hf_qlora.py ${TRAIN_ARGS[*]}"
set +e
python3 training/train_hf_qlora.py "${TRAIN_ARGS[@]}" 2>&1 | tee logs/train.log
RC=${PIPESTATUS[0]}
set -e

if [ "$RC" -ne 0 ]; then
    if grep -qi "out of memory" logs/train.log; then
        BS="$(grep -m1 '^batch-size:' "configs/presets/${PRESET}.yaml" | cut -d: -f2 | xargs)"
        if [ "${BS:-0}" -gt 1 ]; then
            NEW=$((BS / 2)); GA=$(( $(grep -m1 '^grad-accum:' "configs/presets/${PRESET}.yaml" | cut -d: -f2 | xargs) * 2 ))
            say "OOM at batch $BS -> retrying at batch $NEW / grad-accum $GA (same effective batch)"
            python3 training/train_hf_qlora.py "${TRAIN_ARGS[@]}" \
                --batch-size "$NEW" --grad-accum "$GA" 2>&1 | tee logs/train.log
        else
            say "OOM at batch 1 -> add --max-len 384 (or 256), or a smaller preset"
            die "training failed"
        fi
    elif grep -qi "out of memory" logs/train.log; then
        die "training failed"
    else
        tail -25 logs/train.log >&2
        die "training failed (logs/train.log)"
    fi
fi

# ---------------------------------------------------------------- 3. verify
say "saved-checkpoint self-check"
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); r = json.loads((d / "train_report.json").read_text())
print(f"  params {r['parameters']:,}  steps {r['steps']} x batch {r['batch_size']} "
      f"(accum {r['grad_accum']})  mode {r['mode']}")
print(f"  loss {r['first_loss']:.4f} -> {r['last_loss']:.4f}   final probe {r['final_probe']:.4f}")
print(f"  prompt fingerprint {r['prompt_fingerprint']}")
if not (d / "prompt_format.json").exists():
  raise SystemExit("  missing prompt_format.json — evaluation would refuse this checkpoint; do not proceed")
PY

# ---------------------------------------------------------------- 4. evaluate
EVAL_DATA="${DATA%_train.jsonl}_eval.jsonl"
if [ -f "$EVAL_DATA" ]; then
    say "evaluate on $EVAL_DATA"
    python3 scripts/run_phase1.py --backend hf --model-id "$OUT" \
        --dataset jsonl --data-path "$EVAL_DATA" \
        --items 20 --seeds 1 --particles 8 --max-new-tokens 512 \
        2>&1 | tee logs/eval.log | tail -20
else
    say "evaluate: skipped (no $EVAL_DATA)"
fi

# ---------------------------------------------------------------- 5. export
say "export safetensors + gguf + .wsmc"
python3 scripts/export_model.py --model "$OUT" --out "$OUT/export" --format all \
    2>&1 | tee logs/export.log | tail -6

printf '\n%sDone.%s checkpoint: %s   export: %s/export\n' "$GREEN" "$RESET" "$OUT" "$OUT"
printf 'Read results/phase1_report.md for the grid; logs/ has one file per step.\n'
