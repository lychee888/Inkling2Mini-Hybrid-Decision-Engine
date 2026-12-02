# Install

You need two pieces: a model server, and this engine. They run as separate processes
because the engine reads log probabilities while the server keeps serving text.

Our code has no dependencies outside the Python standard library (3.10+).

---

## Option A: vLLM (recommended)

vLLM is the simpler path. Nothing in vLLM gets patched.

### 1. Install vLLM

Inkling-2-Mini support lives on vLLM main and is not in a tagged release yet, so a stable
`pip install vllm` will fail to load the model. Install a nightly build:

```bash
bash scripts/install-vllm.sh
# equivalent to:
#   pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
```

### 2. Serve the model

```bash
export VLLM_USE_RUST_FRONTEND=0        # required for the Anthropic /v1/messages endpoint
bash scripts/serve-vllm.sh /path/to/Inkling-2-Mini 8000
```

`scripts/serve-vllm.sh` is a thin wrapper around:

```bash
vllm serve "$MODEL" --served-model-name inkling-2-mini \
  --max-model-len 8192 --gpu-memory-utilization 0.80 --max-logprobs 200058
```

`--max-logprobs` must be at least the vocabulary size; without it the label tokens may fall
outside the returned window.

### 3. Install and start the engine

```bash
pip install -e .                      # provides `hybrid-decide` and `hybrid-decide-router`
hybrid-decide --port 8898 --adapter vllm --engine http://127.0.0.1:8000
```

### 4. Verify

```bash
curl -s localhost:8898/v1/decide -H 'Content-Type: application/json' -d '{
  "kind":"choice","state":"refund requested 45 days after delivery, policy window is 30 days",
  "question":"Approve the refund?","options":["yes","no"]}'
```

You should get `"selected": "no"` with a probability map containing both keys.

---

## Option B: llama.cpp

Use this when you want a GGUF, a smaller footprint, or no Python inference stack.

### 1. Build the patched server

```bash
bash scripts/build-llama-cpp.sh /opt/llama.cpp
```

That clones llama.cpp at the pinned commit, applies
`patches/w4-llama-cpp-hybrid-score-15fcfc7.patch`, and builds `llama-server` with CUDA. The
patch adds `POST /hybrid-score`, which returns full-vocabulary log probabilities at the
end-of-prompt position. Stock llama.cpp has no HTTP way to get those.

### 2. Serve a GGUF

Any Inkling-2-Mini GGUF works, for example the Unsloth UD quants:

```bash
bash scripts/serve-llama.sh /models/Inkling-2-Mini-UD-Q3_K_XL.gguf 8899
```

which runs:

```bash
llama-server -m "$MODEL" --port 8899 -ngl 999 -c 16384 --hybrid-score
```

`--hybrid-score` is the switch. Without it the endpoint answers `501` on purpose, so an
unpatched or unflagged build behaves exactly like stock.

### 3. Start the engine

```bash
pip install -e .
hybrid-decide --port 8898 --adapter llamacpp-native --engine http://127.0.0.1:8899
```

---

## Optional: one port for chat and decisions

```bash
hybrid-decide-router --port 8080 \
  --engine http://127.0.0.1:8000 --decisions http://127.0.0.1:8898
```

Then `POST :8080/v1/decide` and `POST :8080/v1/chat/completions` both work, `GET :8080/healthz`
reports both upstreams, and SSE replies stream through unbuffered.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `vllm serve` fails: unknown architecture / no `inkling2` | Stable vLLM. Install the nightly (`scripts/install-vllm.sh`). |
| Anthropic clients fail, `/v1/messages` 404s | Rust frontend. `export VLLM_USE_RUST_FRONTEND=0` and restart. |
| `404` naming the model | Served name differs. Keep `--served-model-name inkling-2-mini` or ask for the name `/v1/models` reports. |
| llama.cpp `/hybrid-score` returns `501` | Started without `--hybrid-score`. |
| Engine returns `503` "engine not healthy" | Wrong `--engine` URL, or the model server is still loading. |
| Label ids missing from the logprob window | vLLM started without a large enough `--max-logprobs`. |
| `confidence_status: "uncalibrated"` | No calibration artifact matched this adapter/quant/option count. Result is still usable as a preference; do not read `confidence` as accuracy. |
| Slow first request | Server warmup and CUDA graph capture. Subsequent calls are much faster. |

## Verifying a build

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py'   # 71 tests, no server needed
INKLING_VLLM_BASE=http://127.0.0.1:8000 python3 tools/smoke_vllm_adapter.py   # needs a live server
```
