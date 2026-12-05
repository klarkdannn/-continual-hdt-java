#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/data"
BASE="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main"
for FILE in longmemeval_s_cleaned.json longmemeval_oracle.json; do
  if [[ ! -s "$ROOT/data/$FILE" ]]; then
    echo "Downloading $FILE from the official LongMemEval dataset repository..."
    curl -L --fail --retry 3 "$BASE/$FILE" -o "$ROOT/data/$FILE"
  fi
done
echo "Dataset files are in $ROOT/data"
