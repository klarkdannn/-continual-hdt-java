#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

fail=0
for tool in java mvn ollama curl; do
  if command -v "$tool" >/dev/null 2>&1; then
    printf '[OK] %s: ' "$tool"
    case "$tool" in
      java) java -version 2>&1 | head -n 1 ;;
      mvn) mvn -version 2>&1 | head -n 1 ;;
      ollama) ollama --version 2>&1 | head -n 1 ;;
      curl) curl --version 2>&1 | head -n 1 ;;
    esac
  else
    echo "[MISSING] $tool"
    fail=1
  fi
done

if [[ -s data/longmemeval_s_cleaned.json ]]; then
  echo "[OK] LongMemEval-S dataset downloaded"
else
  echo "[MISSING] data/longmemeval_s_cleaned.json (run ./download_dataset.sh)"
  fail=1
fi

if command -v ollama >/dev/null 2>&1; then
  OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
  if curl -fsS "${OLLAMA_URL%/}/api/tags" >/tmp/hdt-ollama-tags.json 2>/dev/null; then
    if grep -q 'qwen3.5:0.8b' /tmp/hdt-ollama-tags.json; then echo '[OK] qwen3.5:0.8b installed'; else echo '[MISSING] qwen3.5:0.8b (run ollama pull qwen3.5:0.8b)'; fi
    if grep -q 'nomic-embed-text' /tmp/hdt-ollama-tags.json; then echo '[OK] nomic-embed-text installed'; else echo '[MISSING] nomic-embed-text (run ollama pull nomic-embed-text)'; fi
  else
    echo "[MISSING] Ollama API at ${OLLAMA_URL} (start one Ollama server)"
    fail=1
  fi
fi

if [[ "$fail" -ne 0 ]]; then
  echo 'Some prerequisites are missing. See README_RU.md.'
  exit 1
fi

echo 'Environment check completed.'
