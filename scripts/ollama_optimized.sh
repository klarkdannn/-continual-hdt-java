#!/usr/bin/env bash
# Start an isolated Ollama server with FlashAttention and Q8_0 KV cache on port 11436.
set -euo pipefail
export OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT:-11436}"
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
if curl -fsS "http://${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
  echo "Ollama is already listening on ${OLLAMA_HOST}. Use that server or choose another OLLAMA_PORT." >&2
  exit 1
fi
exec ollama serve
