#!/usr/bin/env bash
# Serve Inkling-2-Mini for the decision engine.
#   bash scripts/serve-vllm.sh /path/to/Inkling-2-Mini [port]
set -euo pipefail

MODEL="${1:?usage: serve-vllm.sh <model-path-or-hf-id> [port]}"
PORT="${2:-8000}"

export VLLM_USE_RUST_FRONTEND=0   # the Rust frontend has no /v1/messages

echo "serving $MODEL on 127.0.0.1:$PORT (python frontend, logprobs window 200058)"
exec vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name inkling-2-mini \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.80 \
  --max-logprobs 200058
