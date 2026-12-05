#!/usr/bin/env bash
# Start an isolated reference Ollama server with F16 KV cache on port 11435.
set -euo pipefail
export OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT:-11435}"
export OLLAMA_FLASH_ATTENTION=0
export OLLAMA_KV_CACHE_TYPE=f16
if curl -fsS "http://${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
  echo "Ollama is already listening on ${OLLAMA_HOST}. Use that server or choose another OLLAMA_PORT." >&2
  exit 1
fi
exec ollama serve
