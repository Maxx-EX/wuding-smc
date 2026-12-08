#!/usr/bin/env bash
# Thin wrapper: every line of behaviour lives in train.py, so bash and Python entry points cannot drift.
#   ./train.sh medium   ==   python3 train.py medium
set -euo pipefail
cd "$(dirname "$0")"
exec python3 train.py "$@"
