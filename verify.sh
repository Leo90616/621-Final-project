#!/usr/bin/env bash
# One-command verification of the saved results, without a GPU (about 1-3 minutes).
#
#   ./verify.sh
#
#   1. creates .venv (Python >= 3.10) with the base packages and pytest, if it does not exist
#      (no PyTorch: nothing here runs a neural model)
#   2. runs the offline test suite
#   3. runs scripts/verify_results.py: reruns the lexical retrievers, rebuilds every prompt,
#      re-scores every saved model answer and regenerates the final report, comparing each
#      against the files in results/
#
# Set PYTHON=/path/to/python3.x to choose the interpreter used to create .venv.
# Needs internet the first time only (pip packages and tiktoken's tokenizer file).
set -euo pipefail
cd "$(dirname "$0")"
start=$(date +%s)

if [ ! -x .venv/bin/python ]; then
  PY="${PYTHON:-}"
  if [ -z "$PY" ]; then
    for c in python3.13 python3.12 python3.11 python3.10 python3; do
      if command -v "$c" >/dev/null 2>&1 &&
         "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        PY="$c"; break
      fi
    done
  fi
  if [ -z "$PY" ]; then
    echo "Python 3.10 or newer is required (macOS: brew install python@3.11)." >&2
    exit 1
  fi
  echo "== Creating .venv with $PY"
  "$PY" -m venv .venv
  .venv/bin/python -m pip install -q -U pip
  .venv/bin/python -m pip install -q -e ".[dev]"
fi

echo "== Step 1/2: offline tests"
.venv/bin/python -m pytest -q -p no:cacheprovider

echo
echo "== Step 2/2: reproduce the saved results"
.venv/bin/python scripts/verify_results.py

echo
echo "Done in $(( $(date +%s) - start )) s. Scratch output: results/verify/"
