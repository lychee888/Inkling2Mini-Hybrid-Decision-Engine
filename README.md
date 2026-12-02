# Inkling Hybrid Decision Engine

One inference engine. Text and decision output, from the same weights.

A Jev-style decision model answers a typed question with a labelled answer and a
confidence number instead of a paragraph. Route this ticket. Classify this text. Accept or
decline this request. Pick which tool to call. Flag this content. You give it a situation
and the options you allow, and it gives back the option it prefers plus a probability for
every option, so the result can be thresholded, logged and reviewed later.

Those models are useful anywhere a human would otherwise read a paragraph and guess what
the system meant. Triage queues, moderation, form routing, policy checks, tool selection,
and the accept-or-decline calls that sit inside almost every workflow.

What this project adds is that you no longer need a second deployment to get them. The same
engine that serves ordinary chat on the OpenAI endpoint also serves those typed decisions
with probabilities. One process, one copy of the weights, both surfaces. If you are
running on a single GPU, that is the difference between shipping the feature and not
shipping it.

It runs on ordinary hardware and it answers in well under a second.

## Why this instead of just asking a chatbot

Ask a chat model to pick option B and you get a paragraph. Somewhere in that paragraph
there is an answer, and you have to trust that the model actually meant it. If it was
unsure, you usually cannot tell.

This engine skips the paragraph. It reads the model's own preference at the moment it
would have answered, and hands you the numbers directly:

```
situation: customer wants a refund 45 days after delivery, outside our 30-day window
options:   yes, no
result:    no        confidence: 0.73
           p(yes) = 0.27   p(no) = 0.73
```

That is the whole difference. No parsing, no guessing at tone, and no second model.

Two consequences worth spelling out.

The probabilities are auditable. "The system said 0.73" can be logged, compared against a
threshold, and reviewed after the fact. "The system wrote a paragraph that felt confident"
cannot. If you have ever tried to explain to an auditor why a model made a call, this is
the difference between a number and a transcript.

And it is small. A 12.9 GB quantised build answers on a single desktop GPU. The same job
through a frontier chat model costs more, runs slower, and returns something you still have
to parse.

## One port, two surfaces

Both live on the same engine, and a small router in `src/hybrid_decision/router.py` puts
them behind one address. It is the same shape the earlier QFN hybrid engine used.

```
/v1/decide      -> decision service (typed choice, 2 to 256 options)
/v1/systemone   -> decision service (Jev-shaped multi-question)
everything else -> the model engine (/v1/chat/completions, /v1/completions, /v1/models)
```

```bash
python3 -m hybrid_decision.router --port 8080 \
  --engine http://127.0.0.1:8896 --decisions http://127.0.0.1:8898
```

Clients then talk to one address. Streaming replies pass through unbuffered. It is standard
library only, no nginx, and it was verified end to end against vLLM with both a normal and
a streaming request.

## How it works, without the jargon

A language model, when it is about to reply, has a ranked list of what it would say next.
That list is a preference, and preferences are decisions.

We take the model, show it your situation, and look at how it ranked your actual options
at that exact point. Normalise those few numbers and you have probabilities. No sampling,
no generation, no prompt tricks. The technical name for the operation is a masked softmax
over the option tokens; the honest description is that we ask the model which one it
prefers and record the answer.

Calibration comes on top: a small fit that turns raw preference into a probability you
can compare against a threshold.

## What we measured

We scored 13 quantised builds of the same model on 231 public benchmark items, then
compared against a published reference system on the same rows.

| Build | Size | Accuracy |
|---|---|---|
| IQ3_M | 12.9 GB | **80.5%** |
| Q6_K | 23.5 GB | 80.1% |
| UD-IQ4_XS | 15.7 GB | 80.1% |
| Q3_K_M | 13.7 GB | 79.7% |
| IQ3_XXS | 11.7 GB | 79.2% |
| UD-Q8_K_XL | 22.9 GB | 79.2% |
| Jev 1.13.0 (published) | not disclosed | 86.6% |

![Accuracy by quant](docs/charts/chart1-accuracy-vs-size.png)

Two things fall out of that table.

**Quantisation is nearly free.** The accuracy spread across 11.7 GB to 27.8 GB is 1.3
points. If you are short on memory, the 12.9 GB build is not a compromise. That result
was the point of the study and it held up.

**We are about 6 points behind the reference system.** We are not going to hide that. The
gap is not spread evenly, and that is the interesting part.

| Task family | Items | Accuracy |
|---|---|---|
| extraction, tool selection, routing, single-fact lookup | 72 | 100% |
| intent | 24 | 96% |
| ordinal | 12 | 92% |
| policy | 12 | 83% |
| irrelevance (accept or decline) | 74 | 77% |
| multi-hop reasoning | 18 | 72% |
| long policy chains | 19 | 68% |
| probability judgement | 10 | 50% |
| date, currency and credit arithmetic | 15 | 33% |

We are competitive on classification and routing. We are weak where the answer requires
arithmetic or date maths, which is exactly what a single forward pass is bad at. Work on
that slice is in progress.

## Quickstart

Two processes: a model server, and this engine. They stay separate because the engine reads
log probabilities while the server keeps serving text. Our code needs nothing outside the
Python standard library.

Full walkthrough for both engines, hardware sizing and a troubleshooting table:
[INSTALL.md](INSTALL.md). If you are an agent rather than a person, the operating contract is
in [skills/inkling-decide/SKILL.md](skills/inkling-decide/SKILL.md).

You need the weights from
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(Apache 2.0, published upstream, not redistributed here), or a GGUF quant such as the
Unsloth UD builds.

### 1. Serve the model

**vLLM** is the recommended path. Inkling support is on vLLM main and not in a tagged
release yet, so install a nightly build:

```bash
pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
export VLLM_USE_RUST_FRONTEND=0
vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini \
  --max-model-len 8192 --gpu-memory-utilization 0.80 --max-logprobs 200058
```

**llama.cpp**, if you would rather use a GGUF:

```bash
bash scripts/build-llama-cpp.sh /opt/llama.cpp
/opt/llama.cpp/build/bin/llama-server \
  -m Inkling-2-Mini-UD-Q3_K_XL.gguf --port 8899 -ngl 999 -c 16384 --hybrid-score
```

### 2. Start the decision service

```bash
export PYTHONPATH=src

# against vLLM
python3 -m hybrid_decision.service --port 8898 --adapter vllm \
  --engine http://127.0.0.1:8000

# or against llama.cpp
python3 -m hybrid_decision.service --port 8898 --adapter llamacpp-native \
  --engine http://127.0.0.1:8899
```

### 3. Optional: put both surfaces on one port

```bash
python3 -m hybrid_decision.router --port 8080 \
  --engine http://127.0.0.1:8000 --decisions http://127.0.0.1:8898
```

Text is then `POST :8080/v1/chat/completions` and decisions are `POST :8080/v1/decide`.

### 4. Ask for a decision

```bash
curl -s localhost:8898/v1/decide -H 'Content-Type: application/json' -d '{
  "kind": "choice",
  "state": "customer wants a refund 45 days after delivery, outside our 30-day window",
  "question": "Should we approve the refund?",
  "options": ["yes", "no"]
}'
```

```json
{"selected": "no", "probabilities": {"yes": 0.198, "no": 0.802},
 "raw_max_probability": 0.802, "confidence": 0.604, "schema": "qfn.decide/1"}
```

### Hardware

The 12.9 GB quantised build runs on a 24 GB card. The NVFP4 checkpoint we serve wants
about 40 GB. Long context is the memory driver, so size the card against the KV cache you
need, not just the weights.

## Which engine, and what we add

**vLLM** runs unmodified. We install their wheel and talk to it over the documented OpenAI
API, so there is no patch and no fork to maintain. The one thing to know is that Inkling
support lives on vLLM main rather than in a tagged release, and the Python frontend has to
be enabled for the Anthropic `/v1/messages` endpoint that tools like Claude Code call.

**llama.cpp** does need a patch, because stock llama.cpp has no way to return full-vocabulary
log probabilities at the end-of-prompt position. That patch ships here
(`patches/w4-llama-cpp-hybrid-score-15fcfc7.patch`) and adds `POST /hybrid-score`. It is part
of the package, not an optional extra. The `--hybrid-score` flag is the switch: without it
the endpoint answers 501 on purpose, so a stock build behaves exactly like stock. Text
serving works either way.

Decisions go through `src/hybrid_decision/vllm_adapter.py` for vLLM and
`src/hybrid_decision/native_adapter.py` for llama.cpp. Both return the same shape:
option keys, probabilities, per-label raw scores, timings, and a digest of the prompt so
you can prove later what was scored.

Smoke test either one:

```bash
INKLING_VLLM_BASE=http://127.0.0.1:8000 python3 tools/smoke_vllm_adapter.py
```

## How the numbers were produced

Every model was scored the same way: one forward pass per item, log probabilities read at
the end of the prompt, masked to the option tokens, temperature zero, no generation. The
231 items are the public rows of JevBench v1.2, and the reference column is that
benchmark's own published outcome for each row.

The scoring harness and the frozen development sets are not part of this repository. What
ships here is the engine, its tests, the calibration profiles it needs, and the results
above.

## What this is not

It is not a chat model that got smarter. It is a decision layer over an existing one.

It is not a replacement for per-domain training. We did zero training here; the whole
result comes from reading a model that already exists, plus calibration.

It is not state of the art. A larger reference system beats it by six points on this
benchmark, and on arithmetic-heavy items by a lot more than that.

## Layout

```
src/hybrid_decision/   service, gateway, adapters (llama.cpp and vLLM), calibration, router
tests/                 unit tests for the engine
profiles/              model profile, surface definition and calibration curves
patches/               the llama.cpp patch that adds the scoring endpoint
scripts/               one-command build for the patched llama.cpp server
tools/                 reference scorer used by the adapters, plus the vLLM smoke test
docs/charts/           the plots used above
```

## Tests

```bash
PYTHONPATH=src:tools python3 -m unittest discover -s tests -p 'test_*.py'
```

71 tests, none of them need a model server. The integration suite, which drives a live
vLLM or llama.cpp endpoint, and the evaluation harness that produced the numbers above are
not part of this repository.

## License

Apache 2.0. See LICENSE and NOTICE. Model weights belong to their upstream publisher.
