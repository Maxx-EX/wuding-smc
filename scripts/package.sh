#!/usr/bin/env bash
# Build the release archive, then prove the archive works before handing it over.
#
#   1. tests pass in the working tree          -> nothing ships that is already broken
#   2. staging copy excludes caches and junk   -> no .pyc / .pytest_cache / stray logs
#   3. MANIFEST.sha256 written inside the zip  -> the receiver can verify integrity
#   4. optional wheel (pip install -e style)   -> `pip install wuding_smc-*.whl` works
#   5. unzip into a temp dir and re-run tests  -> "green here" cannot hide a missing file
#
# Usage: bash scripts/package.sh [out-dir]      (default: parent of the repo root)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="$(grep -m1 '^version' pyproject.toml | sed -E 's/.*"(.*)".*/\1/')"
MINI=0
if [ "${1:-}" = "--mini" ]; then MINI=1; shift; fi
OUT_DIR="${1:-$(dirname "$ROOT")}"
NAME="wuding-smc-v${VERSION}"
[ "$MINI" = "1" ] && NAME="${NAME}-mini"
ZIP="${OUT_DIR}/${NAME}.zip"

echo "== 1/5 tests =="
if [ "$MINI" = "1" ]; then
    echo "   mini build: skipping tests (code-only archive)"
else
    python3 -m pytest tests -q 2>&1 | tail -3
fi

echo "== 2/5 staging =="
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
MINI_EXCLUDES=()
if [ "$MINI" = "1" ]; then
    # A ~100 KB code-only archive for uploading over a phone tether, or into a notebook that only
    # needs the training path. It is NOT verifiable in a clean room (no fixture checkpoint, no
    # test data), which is why it prints a warning rather than pretending to be the full package.
    MINI_EXCLUDES=(--exclude='checkpoints' --exclude='data' --exclude='results'
                   --exclude='docs' --exclude='tests' --exclude='SPEC.md')
fi
rsync -a \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
  --exclude='.git' --exclude='*.log' --exclude='.DS_Store' \
  --exclude='dist' --exclude='build' --exclude='*.egg-info' \
  --exclude='checkpoints/tiny_hf_cpu' --exclude='step[0-9]*' \
  "${MINI_EXCLUDES[@]}" \
  "$ROOT/" "$STAGE/${NAME}/"

# The archive is a snapshot of the working tree, so the byte-compiled caches that regenerate on
# first import must not be inside it; check rather than assume.
if find "$STAGE" -name '__pycache__' -o -name '*.pyc' | grep -q .; then
  echo "staging still contains caches — aborting" >&2
  exit 1
fi

echo "== 3/5 manifest =="
( cd "$STAGE/${NAME}" && find . -type f ! -name MANIFEST.sha256 -print0 \
    | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
echo "   $(wc -l < "$STAGE/${NAME}/MANIFEST.sha256") files hashed"

echo "== 4/5 wheel (optional) =="
if python3 -c "import build" 2>/dev/null; then
  ( cd "$STAGE/${NAME}" && python3 -m build --wheel --outdir "$STAGE/wheel" >/dev/null 2>&1 ) \
    && echo "   wheel: $(ls "$STAGE/wheel" 2>/dev/null | head -1)" \
    || echo "   wheel build failed (non-fatal)"
else
  echo "   'build' not installed — skipping wheel (pip install build to enable)"
fi

echo "== 5/5 archive + clean-room check =="
if [ "$MINI" = "1" ]; then
    echo "   mini build: no clean-room run (fixture and tests are not in this archive)"
fi
rm -f "$ZIP"
( cd "$STAGE" && zip -qr "$ZIP" "$NAME" )
CHECK="$(mktemp -d)"
trap 'rm -rf "$STAGE" "$CHECK"' EXIT
( cd "$CHECK" && unzip -q "$ZIP" )
if [ "$MINI" = "0" ]; then
    ( cd "$CHECK/${NAME}" && python3 -m pytest tests -q 2>&1 | tail -2 )
    ( cd "$CHECK/${NAME}" && python3 scripts/smoke_demo.py >/dev/null && echo "   smoke_demo ok in clean copy" )
else
    ( cd "$CHECK/${NAME}" && python3 -c "import ast,pathlib;[ast.parse(p.read_text()) for p in pathlib.Path('.').rglob('*.py')]" \
        && echo "   all .py parse in clean copy" )
fi

if [ -d "$STAGE/wheel" ]; then
  cp "$STAGE"/wheel/*.whl "$OUT_DIR/" 2>/dev/null || true
fi

SIZE="$(du -h "$ZIP" | cut -f1)"
COUNT="$(unzip -l "$ZIP" | tail -1 | awk '{print $2}')"
echo
echo "== done =="
echo "   $ZIP  (${SIZE}, ${COUNT} files, v${VERSION})"
echo "   verify with: unzip -q ${NAME}.zip && cd ${NAME} && sha256sum -c MANIFEST.sha256 | tail -3"