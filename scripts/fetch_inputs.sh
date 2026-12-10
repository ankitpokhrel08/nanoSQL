#!/bin/sh
# Copy small files from mounted Kaggle kernel outputs (/kaggle/input/**/artifacts/...) into our artifacts/.
#   sh scripts/fetch_inputs.sh tokenizers/v3_8192.json data/sql_corpus/val.txt
# Fails loudly if a file isn't found.
set -e
A="${NANOSQL_ARTIFACTS:-artifacts}"
for f in "$@"; do
  src=$(find /kaggle/input -path "*/artifacts/$f" 2>/dev/null | head -1)
  [ -n "$src" ] || { echo "not found in /kaggle/input: artifacts/$f" >&2; exit 1; }
  mkdir -p "$A/$(dirname "$f")"
  cp -r "$src" "$A/$f"
  echo "copied $src -> $A/$f"
done
