#!/usr/bin/env bash
# Build the Gradescope autograder .zip for a given lab (default: lab01).
# Bundles the minitransformer package so grading needs no network access.
#
#   ./autograder/make_zip.sh            # builds lab01
#   ./autograder/make_zip.sh lab02      # builds lab02 (once it exists)
set -euo pipefail

LAB="${1:-lab01}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # repo root
SRC="$ROOT/autograder/$LAB"
OUT="$ROOT/autograder/build"
STAGE="$(mktemp -d)"

mkdir -p "$OUT"
cp "$SRC/run_autograder" "$SRC/setup.sh" "$SRC/run_tests.py" "$SRC/requirements.txt" "$STAGE/"
chmod +x "$STAGE/run_autograder" "$STAGE/setup.sh"

# bundle the installable package under ./pkg
mkdir -p "$STAGE/pkg"
cp -r "$ROOT/minitransformer" "$STAGE/pkg/"
cp "$ROOT/pyproject.toml" "$STAGE/pkg/"
cp "$ROOT/README.md" "$STAGE/pkg/" 2>/dev/null || true

( cd "$STAGE" && zip -r -q "$OUT/autograder_${LAB}.zip" . )
rm -rf "$STAGE"
echo "built $OUT/autograder_${LAB}.zip"
