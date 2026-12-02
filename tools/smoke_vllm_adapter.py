#!/usr/bin/env python3
"""Smoke test for the vLLM decision adapter against a live OpenAI server.

Usage:
    INKLING_VLLM_BASE=http://127.0.0.1:8896 INKLING_VLLM_MODEL=inkling-2-mini \
        python3 tools/smoke_vllm_adapter.py

Verifies: health, served identity, prompt tokenisation, label-echo capture,
digest integrity, and prints the decision + confidence from the masked softmax.
Run this before trusting any batch scoring through the vLLM backend.
"""
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from hybrid_decision.vllm_adapter import VLLMAdapter, softmax_over  # noqa: E402
from hybrid_decision.engine_adapter import ScoreRequest, sha256_token_ids  # noqa: E402

BASE = os.environ.get("INKLING_VLLM_BASE", "http://127.0.0.1:8896")
MODEL = os.environ.get("INKLING_VLLM_MODEL", "inkling-2-mini")
PROFILE = os.environ.get("INKLING_PROFILE",
                         os.path.join(HERE, "profiles", "inkling2-mini", "profile.json"))

PROMPT = ("Decide whether the request should be approved or declined.\n"
          "Request: customer asks for a refund 45 days after delivery, outside the "
          "30-day window.\nOptions: yes, no\nAnswer:")


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def main():
    profile = json.load(open(PROFILE))
    ad = VLLMAdapter(BASE, profile, model=MODEL)
    assert ad.health(), "engine /health not OK"
    ident = ad.identity()
    assert ident.get("model_id") == MODEL, f"unexpected served model: {ident}"

    pids = post("/tokenize", {"model": MODEL, "prompt": PROMPT})["tokens"]
    lab_yes = post("/tokenize", {"model": MODEL, "prompt": " yes"})["tokens"][0]
    lab_no = post("/tokenize", {"model": MODEL, "prompt": " no"})["tokens"][0]

    req = ScoreRequest(request_id="smoke-1", prompt_ids=pids,
                       label_ids=[lab_yes, lab_no], profile_id="inkling2-mini",
                       prompt_digest=sha256_token_ids(pids),
                       terminal_position=len(pids) - 1)
    res = ad.score(req)
    probs = softmax_over(res.scores)
    pick = "yes" if probs[0] > probs[1] else "no"
    assert res.verification.get("prompt_digest_match") is True
    assert len(res.scores) == 2
    print(f"model={ident['model_id']} max_model_len={ident.get('max_model_len')}")
    print(f"raw logprobs [yes,no]={[round(s, 4) for s in res.scores]}")
    print(f"decision={pick} confidence={max(probs):.4f} probs={[round(p, 4) for p in probs]}")
    print(f"timings={res.timings}")
    assert pick == "no", "sanity prompt (45 days, 30-day window) should decline"


if __name__ == "__main__":
    main()
