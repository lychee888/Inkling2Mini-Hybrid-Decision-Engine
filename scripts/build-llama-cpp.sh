#!/usr/bin/env bash
# Build the llama.cpp server this project expects, patch included.
#
#   bash scripts/build-llama-cpp.sh /opt/llama.cpp
#
# What it does: clones llama.cpp at the pinned commit our patch targets, applies
# patches/w4-llama-cpp-hybrid-score-15fcfc7.patch, and builds llama-server with
# CUDA. The patch adds POST /hybrid-score, which is what lets the engine read a
# decision in one pass instead of K separate calls.
#
# The endpoint stays disabled until you start the server with --hybrid-score.
# That is deliberate: the flag is the switch, not the build.
set -euo pipefail

DEST="${1:-$HOME/llama.cpp}"
PATCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/patches/w4-llama-cpp-hybrid-score-15fcfc7.patch"
PIN=15fcfc7

[[ -f "$PATCH" ]] || { echo "patch not found: $PATCH" >&2; exit 1; }

if [[ -d "$DEST/.git" ]]; then
  echo "using existing checkout: $DEST"
  git -C "$DEST" fetch --all --tags --quiet
else
  echo "cloning llama.cpp into $DEST"
  git clone --quiet https://github.com/ggml-org/llama.cpp "$DEST"
fi

git -C "$DEST" checkout --quiet "$PIN"
echo "checked out $PIN"

if git -C "$DEST" apply --check "$PATCH" 2>/dev/null; then
  git -C "$DEST" apply "$PATCH"
  echo "applied $(basename "$PATCH")"
elif git -C "$DEST" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patch already applied, continuing"
else
  echo "patch does not apply cleanly at $PIN." >&2
  echo "If upstream moved, re-pin and regenerate the patch; do not hand-edit it." >&2
  exit 2
fi

JOBS="$(nproc)"
echo "building with $JOBS jobs"
cmake -S "$DEST" -B "$DEST/build" -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$DEST/build" --config Release -j "$JOBS" --target llama-server

BIN="$DEST/build/bin/llama-server"
[[ -x "$BIN" ]] || { echo "build finished but $BIN is missing" >&2; exit 3; }

cat <<EOF

built: $BIN

Run it with the endpoint enabled:

  $BIN -m /path/to/inkling-2-mini-IQ3_M.gguf --port 8899 -ngl 999 -c 16384 --hybrid-score

Without --hybrid-score the server answers /hybrid-score with a 501 and a message
telling you to start it with the flag.
EOF
