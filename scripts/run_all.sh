#!/usr/bin/env bash
# Full local verification chain: tests -> demo -> phase 1 grid -> gates.
# Any failure stops the chain (set -e) — a green exit here is the release condition.
set -euo pipefail
cd "$(dirname "$0")/.."

ITEMS="${ITEMS:-24}"
SEEDS="${SEEDS:-3}"

echo "== 1/4 tests =="
python3 -m pytest tests -q

echo "== 2/4 smoke demo =="
python3 scripts/smoke_demo.py --particles 4 > /tmp/wuding_demo.txt
grep -q "extracted answer" /tmp/wuding_demo.txt

echo "== 3/4 phase 1 grid (${ITEMS} items x ${SEEDS} seeds) =="
python3 scripts/run_phase1.py --items "$ITEMS" --seeds "$SEEDS" > /tmp/wuding_phase1.txt
tail -6 /tmp/wuding_phase1.txt

echo "== 4/4 gates =="
python3 scripts/run_gates.py > /tmp/wuding_gates.txt
grep -E "^\*\*Verdict" /tmp/wuding_gates.txt

echo
echo "all green — results/phase1_report.md and results/gates.md are current"
