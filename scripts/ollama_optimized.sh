#!/usr/bin/env bash
# Start a separate Ollama server using FlashAttention and an 8-bit KV cache.
# Quit the Ollama menu-bar app first to avoid a port collision.
set -euo pipefail
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
exec ollama serve
