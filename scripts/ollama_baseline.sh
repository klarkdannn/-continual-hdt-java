#!/usr/bin/env bash
# Start a separate Ollama server using the default F16 KV cache and no forced FlashAttention.
# Quit the Ollama menu-bar app first to avoid a port collision.
set -euo pipefail
export OLLAMA_FLASH_ATTENTION=0
export OLLAMA_KV_CACHE_TYPE=f16
exec ollama serve
