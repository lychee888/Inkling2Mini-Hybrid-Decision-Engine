---
name: inkling-decide
description: "Use when picking from fixed options, yes/no, or UI controls."
version: 0.1.0
author: Lychee
license: Apache-2.0
metadata:
  hermes:
    tags: [decision, classification, triage, routing, yes-no, inkling]
---

# Typed decisions with up to 256 options

Use this engine when the answer must come from a known set. `POST /v1/decide` returns one
probability per option plus a selected key. It reads the model's captured option logits in a
single forward pass. It generates no explanation and uses no trained classifier or adapter.

The engine is a layer over an ordinary model server. It does not serve the model itself, so
an inference server must already be running (vLLM or a patched llama.cpp, see INSTALL.md).

## When it fits

Good uses: routing a message to a team, picking a label, checking a yes/no condition,
choosing among visible UI controls, classifying support tickets.

Put every fact the decision needs into `state`. The service cannot see your conversation,
your files or your earlier turns.

Use ordinary reasoning and tools for open questions, arithmetic, research or planning. A
probability is not permission: a decision score does not authorise sending, buying,
deleting, closing accounts or changing access. Get the user's normal approval for
consequential actions.

## Endpoint and preflight

Read the endpoint from `HYBRID_DECIDE_ENDPOINT`, for example `http://127.0.0.1:8898`, with
no trailing `/v1`. If no endpoint is configured and no server is reachable, ask the operator
instead of inventing a response.

`GET /v1/models` proves only that a model server is up. Before processing real items, send
one known-good decision and check that `selected`, `probabilities` and their sum look sane.

## Request contract

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `choice` or `noul` (boolean yes/no) |
| `state` | yes | The facts of the case |
| `question` | yes | One decision question |
| `options` | choice only | 2 to 256 items: plain strings, or objects with `key` and `description` |

Keys must be unique and nonempty. Prefer short keys and put the meaning in the description.

```bash
curl -s "$HYBRID_DECIDE_ENDPOINT/v1/decide" -H 'Content-Type: application/json' -d '{
  "kind": "choice",
  "state": "customer wants a refund 45 days after delivery, outside our 30-day window",
  "question": "Should we approve the refund?",
  "options": ["yes", "no"]
}'
```

```json
{"schema": "qfn.decide/1", "kind": "choice",
 "probabilities": {"yes": 0.198, "no": 0.802},
 "selected": "no", "selected_label": "B",
 "raw_max_probability": 0.802,
 "confidence": 0.604, "confidence_status": "uncalibrated",
 "arm": "B0"}
```

Omitting `kind` returns `422 unsupported_kind`. That is the most common client mistake.

## Validate the response before using it

1. Require an HTTP success status and a real decision body, not a health response.
2. Require `probabilities` to contain exactly the keys you sent, each finite and between 0
   and 1, summing to about 1.
3. Require `selected` to be the first maximum in request order, and `raw_max_probability` to
   equal that maximum.
4. Never reuse an earlier response after a failure, and never sort or rename options after
   binding a response to its request.

Errors carry an `error` object and no usable probabilities. Never invent probabilities or
treat an unavailable result as a decision.

## Confidence: read the status field

`confidence` is the calibrated value **only** when `confidence_status` is `"calibrated"`.
When it says `"uncalibrated"`, `confidence` is a mechanical transform of the raw probability
and should be treated as a model preference, not a correctness estimate. The service fails
closed this way when no calibration artifact matches the adapter, the model file or the
option count. Check the field; do not assume.

The model's preference is within the list you supplied. It is not evidence that the correct
answer is in that list. Include an explicit `other`, `none` or `abstain` option when the
options may not cover reality.

Do not apply a universal probability threshold as if it had been validated for every task.
Report the selected key, its probability, and the runner-up when the margin matters. Route
close calls to the main model or a human.

## Several questions at once

`POST /v1/systemone` scores a shared state and a map of named questions.

```json
{
  "state": "A customer reports a billing error and needs an answer today.",
  "questions": {
    "route": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"support": "Technical support", "billing": "Billing and invoices"}},
    "urgent": {"type": "noul", "instructions": "Does this need a reply today?"}
  }
}
```

Every question is scored in one pass and returned together. A malformed question fails the
whole request rather than returning a partial answer, so validate the shape before sending.

## Known failure modes

| Symptom | Cause |
|---|---|
| `422 unsupported_kind` | `kind` missing or not `choice`/`noul` |
| `503` with an unhealthy-engine message | model server down or wrong `--engine` URL |
| llama.cpp returns `501` mentioning hybrid score | server started without `--hybrid-score` |
| `404` naming the model | served model name differs from the one you asked for |
| `429`-style queueing or long waits | the server is single-stream; batch your work |

## What this skill does not do

It does not explain its answer, rank options beyond the list, read files, or take actions.
It scores what you send and returns numbers. Everything else is the caller's job.
