#!/usr/bin/env bash
# One command, from a fresh clone to a verified result.
#
#   ./run.sh               install what is missing, test, demo, evaluate, gate, package
#   ./run.sh --quick       dependencies + tests + demo only (~1 min)
#   ./run.sh --full        also rebuild the CPU training fixture and evaluate it (~10 min)
#   ./run.sh --no-install  never touch pip; fail loudly if a dependency is missing
#   ./run.sh --venv        run inside ./.venv (created on first use)
#
# Exit code 0 means every step that ran succeeded. Per-step output goes to logs/<step>.log.
set -euo pipefail
cd "$(dirname "$0")"

MODE="default"
DO_INSTALL=1
USE_VENV=0

while [ $# -gt 0 ]; do
    case "$1" in
        --quick) MODE="quick" ;;
        --full)  MODE="full" ;;
        --no-install) DO_INSTALL=0 ;;
        --venv)  USE_VENV=1 ;;
        -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 && !/^#/ {exit}' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

# ------------------------------------------------------------------ output
BOLD=""; DIM=""; RED=""; GREEN=""; RESET=""
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GREEN=$'\033[32m'; RESET=$'\033[0m'
fi

SUMMARY="$(mktemp)"; trap 'rm -f "$SUMMARY"' EXIT
N=0
TOTAL=0
case "$MODE" in quick) TOTAL=3 ;; full) TOTAL=10 ;; *) TOTAL=6 ;; esac
SLUG=""; LABEL=""; START=0

begin() {  # begin <slug> <label>
    SLUG="$1"; N=$((N + 1)); LABEL="$2"; START=$(date +%s)
    printf '%s[%d/%d]%s %s\n' "$BOLD" "$N" "$TOTAL" "$RESET" "$LABEL"
}

done_ok() {
    local dur=$(( $(date +%s) - START ))
    printf '      %sok%s  %ss\n' "$GREEN" "$RESET" "$dur"
    printf '%s\t%s\t%ss\n' "$LABEL" ok "$dur" >> "$SUMMARY"
}

done_fail() {
    local dur=$(( $(date +%s) - START ))
    printf '      %sFAILED%s  %s\n' "$RED" "$RESET" "$1"
    printf '%s\t%s\t%s\n' "$LABEL" FAILED "$dur" >> "$SUMMARY"
    if [ -f "logs/${SLUG}.log" ]; then
        printf '\n%s--- logs/%s.log (last 40 lines) ---%s\n' "$DIM" "$SLUG" "$RESET" >&2
        tail -40 "logs/${SLUG}.log" >&2
        printf '%s--- full log: %s/logs/%s.log ---%s\n' "$DIM" "$PWD" "$SLUG" "$RESET" >&2
    fi
    print_summary
    exit 1
}

print_summary() {
    printf '\n%sSummary%s\n' "$BOLD" "$RESET"
    awk -F'\t' '{printf "  %-32s %-8s %s\n", $1, $2, $3}' "$SUMMARY"
}

run() {  # run <slug> <label> <command...>
    begin "$1" "$2"; shift 2
    mkdir -p logs
    if "$@" > "logs/${SLUG}.log" 2>&1; then done_ok; else done_fail "see logs/${SLUG}.log"; fi
}

# ------------------------------------------------------------ interpreter
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "python3 not found; install Python >= 3.10" >&2; exit 2; }
"$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "this project needs Python >= 3.10, found $("$PY" -V 2>&1)" >&2; exit 2; }

if [ "$USE_VENV" = "1" ]; then
    [ -x .venv/bin/python ] || { echo "creating .venv"; "$PY" -m venv .venv; }
    PY="$PWD/.venv/bin/python"
fi

printf '%sWuding-SMC%s  %s   mode=%s  install=%s  venv=%s\n\n' \
    "$BOLD" "$RESET" "$("$PY" -V 2>&1)" "$MODE" \
    "$([ "$DO_INSTALL" = 1 ] && echo yes || echo no)" "$([ "$USE_VENV" = 1 ] && echo yes || echo no)"

# ------------------------------------------------------------ 1. deps
MISSING="$("$PY" - <<'PY'
import importlib.util as u
need = {"torch": "torch", "numpy": "numpy", "sympy": "sympy", "yaml": "pyyaml"}
print(" ".join(pkg for mod, pkg in need.items() if u.find_spec(mod) is None))
PY
)"
begin deps "dependencies"
if [ -z "$MISSING" ]; then
    done_ok
elif [ "$DO_INSTALL" = "1" ]; then
    mkdir -p logs
    # shellcheck disable=SC2086
    if "$PY" -m pip install -q $MISSING > logs/deps.log 2>&1; then done_ok; else done_fail "pip install failed"; fi
else
    printf '      %sFAILED%s  missing: %s\n' "$RED" "$RESET" "$MISSING"
    printf '%s\t%s\t%s\n' "$LABEL" FAILED "-" >> "$SUMMARY"
    printf '\nDrop --no-install, or run: %s -m pip install -r requirements.txt\n' "$PY" >&2
    print_summary; exit 1
fi

# ------------------------------------------------------------ 2..6 core
run pytest "test suite"            "$PY" -m pytest tests -q
run demo   "smoke demo"            "$PY" scripts/smoke_demo.py --particles 4

if [ "$MODE" != "quick" ]; then
    run phase1 "phase 1 grid (fixture)" "$PY" scripts/run_phase1.py --items 24 --seeds 1 --particles 8
    run gates  "go/no-go gates"         "$PY" scripts/run_gates.py
    if [ -n "${CI:-}" ]; then
        printf '      %s--%s package: skipped under CI\n' "$DIM" "$RESET"
    else
        run package "package (.zip + manifest)" bash scripts/package.sh
    fi
fi

# ------------------------------------------------------------ 7..10 full
if [ "$MODE" = "full" ]; then
    run tiny-tok "tiny tokenizer fixture" \
        "$PY" scripts/make_tiny_hf_fixture.py --out checkpoints/tiny_tok
    run train "train 1M Qwen2 (CPU)" \
        "$PY" training/train_hf_qlora.py --from-scratch qwen2 \
            --model checkpoints/tiny_tok --data data/cot_train.jsonl \
            --out checkpoints/tiny_hf_cpu --tiny-hidden 128 --tiny-layers 4 \
            --steps 1600 --batch-size 24 --lr 3e-3 --max-len 192 --seed 11 --verify-save
    run eval-tiny "evaluate trained checkpoint" \
        "$PY" scripts/run_phase1.py --backend hf --model-id checkpoints/tiny_hf_cpu \
            --dataset jsonl --data-path data/cot_eval.jsonl --items 24 --seeds 1 \
            --particles 8 --max-new-tokens 48 \
            --out results/phase1_hf.md --json results/phase1_hf.json
    run export "export safetensors/gguf/wsmc" \
        "$PY" scripts/export_model.py --model checkpoints/tiny_hf_cpu --out dist --format all
fi

print_summary
printf '\n%sWhat to read%s\n' "$BOLD" "$RESET"
printf '  results/phase1_report.md   the grid, config hashes in the header\n'
printf '  results/gates.md           §12.5 verdicts\n'
[ "$MODE" = "full" ] && printf '  results/phase1_hf.md       the 1M backbone, scored\n  dist/                      exported model files\n'
printf '  logs/                      one log per step\n'
printf '\n%sNext%s  ./run.sh --full       rebuild the CPU training run, then score it\n' "$BOLD" "$RESET"
printf '       docs/TRAINING.md     the path to your own GPU run\n'