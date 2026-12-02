# Patches

## w4-llama-cpp-hybrid-score-15fcfc7.patch

This patch ships with the project. It is how the llama.cpp backend gets the one thing
stock llama.cpp does not expose over HTTP: full-vocabulary log probabilities at the
end-of-prompt position, in a single call. That is what lets the engine read a decision in
one forward pass instead of K separate calls.

Applied for you by `scripts/build-llama-cpp.sh`. To do it by hand:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 15fcfc7
git apply /path/to/w4-llama-cpp-hybrid-score-15fcfc7.patch
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

Start the server with the flag, or the endpoint stays closed:

```bash
./build/bin/llama-server -m model.gguf --port 8899 -ngl 999 -c 16384 --hybrid-score
```

Without `--hybrid-score` the route answers 501 with "This server does not support the
hybrid score task. Start it with --hybrid-score". That is intentional: the flag is the
switch, so an unpatched or unflagged build behaves exactly like stock upstream.

`src/hybrid_decision/native_adapter.py` talks to `/hybrid-score`.

### The vLLM path needs no patch

vLLM reads label log probabilities through the stock OpenAI `/v1/completions` surface (see
`src/hybrid_decision/vllm_adapter.py` and the method note in its docstring). If you would
rather not build a patched llama.cpp, use vLLM, or implement the label-echo method against
llama-server yourself.

llama.cpp is MIT licensed; this patch is distributed under the same terms as the rest of
this repository (Apache 2.0) and applies cleanly to the pinned upstream commit only. If
upstream moves, re-pin and regenerate the patch rather than hand-editing it.
