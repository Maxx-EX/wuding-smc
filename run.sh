#!/usr/bin/env bash
# Thin wrapper: every line of behaviour lives in run.py, so bash and Python entry points cannot drift.
#   ./run.sh --quick   ==   python3 run.py --quick
set -euo pipefail
cd "$(dirname "$0")"
exec python3 run.py "$@"
