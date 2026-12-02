#!/usr/bin/env bash
# Serve an Inkling-2-Mini GGUF with the hybrid-score endpoint enabled.
#   bash scripts/serve-llama.sh /models/Inkling-2-Mini-UD-Q3_K_XL.gguf [port]
#
# The binary must be the patched build from scripts/build-llama-cpp.sh.
set -euo pipefail

MODEL="${1:?usage: serve-llama.sh <path-to-gguf> [port]}"
PORT="${2:-8899}"
BIN="${LLAMA_SERVER:-llama-server}"

[[ -f "$MODEL" ]] || { echo "no such model: $MODEL" >&2; exit 1; }

echo "serving $MODEL on 127.0.0.1:$PORT with --hybrid-score"
exec "$BIN" -m "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -c 16384 \
  --hybrid-score
