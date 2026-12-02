#!/usr/bin/env bash
# Install a vLLM build that can load Inkling-2-Mini.
#
# Inkling support is on vLLM main, not in a tagged release, so a stable
# `pip install vllm` will fail to load the model. This installs a nightly.
set -euo pipefail

PY="${PYTHON:-python3}"
echo "using: $($PY -V)"

"$PY" -m pip install --upgrade pip >/dev/null
"$PY" -m pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly

echo
echo "verifying Inkling support:"
"$PY" - <<'PYEOF'
import importlib, sys
try:
    importlib.import_module("vllm.models.inkling2")
    import vllm
    print(f"  ok: vllm {vllm.__version__} has vllm.models.inkling2")
except Exception as e:
    print(f"  FAILED: {type(e).__name__}: {e}")
    print("  this build cannot load Inkling-2-Mini; check the wheel index or your arch")
    sys.exit(1)
PYEOF

cat <<'EOF'

Next:
  export VLLM_USE_RUST_FRONTEND=0     # required for the Anthropic /v1/messages endpoint
  bash scripts/serve-vllm.sh /path/to/Inkling-2-Mini 8000
EOF
