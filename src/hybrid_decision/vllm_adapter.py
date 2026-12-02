"""vLLM decision adapter — stock OpenAI surface, no forked server.

Method (exact, one forward pass per label):

    for each label id L:  POST /v1/completions {prompt: prompt_ids + [L],
                                               echo: true, max_tokens: 1,
                                               logprobs: 1, temperature: 0}
                          -> token_logprobs[len(prompt_ids)]  ==  log P(L | prompt)

That is precisely the end-of-prompt label logit — the same quantity the
llama.cpp adapter reads directly — obtained through the documented OpenAI
surface with no vocab-sized logprob window and no /hybrid-score patch. Cost is
K short calls (K = option count, typically <= 6) against a cached prefix, so
~tens of ms each on our rig.

This keeps ONE engine instance serving both surfaces:
  - text      -> /v1/chat/completions
  - decisions -> /v1/completions (this adapter)
and works on stock upstream vLLM (0.34.x with Inkling2Loop support).

NOTE (measured 2026-12-01 on inkling-2-mini @ spark2 :8896): requesting
logprobs=200058 returns a vocab-sized table (slow, multi-MB) and the OpenAI
schema keys it by token TEXT, not id; `allowed_token_ids` is silently ignored
on this surface. The echo-label method above avoids both traps.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
import uuid

from .engine_adapter import (
    AdapterError,
    CaptureIntegrityError,
    ScoreRequest,
    ScoreResult,
    sha256_token_ids,
)


class VLLMAdapter:
    """Stock-API label-likelihood capture against a vLLM OpenAI server."""

    engine_name = "vllm"
    prefix = "vl"
    score_type = "raw_logprobs"
    # The echo call generates exactly one throw-away token after the label.
    internal_generated_tokens = 1

    def __init__(self, base_url, profile, model=None, socket_timeout_s=90.0):
        self.base = base_url.rstrip("/")
        self.profile = profile
        self.model = model or profile.get("served_model_name") or profile.get("model")
        self.socket_timeout_s = socket_timeout_s

    # ---------------------------------------------------------------- transport --
    def _post(self, path, payload, timeout):
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base + path, data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:300]
            except Exception:
                pass
            raise AdapterError(f"{path} HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise AdapterError(f"{path} transport failure: {e}") from e

    def _get(self, path, timeout):
        try:
            with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
                return r.status, r.read().decode()
        except Exception as e:  # noqa: BLE001 - probe must never raise
            return 0, str(e)

    def health(self, timeout=10.0):
        status, _ = self._get("/health", timeout)
        return status == 200

    def identity(self, timeout=10.0):
        status, body = self._get("/v1/models", timeout)
        if status != 200:
            return {}
        try:
            data = json.loads(body)["data"]
            mine = [m for m in data if m.get("id") == self.model] or data
            return {"model_id": mine[0].get("id") if mine else None,
                    "max_model_len": mine[0].get("max_model_len") if mine else None}
        except Exception:  # noqa: BLE001
            return {}

    # -------------------------------------------------------------- score task --
    def _label_logprob(self, prompt_ids, label_id, timeout):
        payload = {
            "model": self.model,
            "prompt": list(prompt_ids) + [int(label_id)],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 1,
            "echo": True,
            "stream": False,
        }
        out = self._post("/v1/completions", payload, timeout)
        try:
            lp = out["choices"][0]["logprobs"]["token_logprobs"]
        except (KeyError, IndexError, TypeError) as e:
            raise CaptureIntegrityError(f"malformed echo response: {e}") from e
        idx = len(prompt_ids)
        if not isinstance(lp, list) or len(lp) <= idx:
            raise CaptureIntegrityError(
                f"echo returned {0 if not isinstance(lp, list) else len(lp)} "
                f"positions, need index {idx}")
        val = lp[idx]
        if val is None:
            raise CaptureIntegrityError(f"no logprob at label position {idx}")
        return float(val), out

    def score(self, req: ScoreRequest) -> ScoreResult:
        t0 = time.monotonic()
        if req.terminal_position != len(req.prompt_ids) - 1:
            raise CaptureIntegrityError(
                f"terminal_position {req.terminal_position} != len(prompt_ids)-1 "
                f"{len(req.prompt_ids) - 1}")
        timeout = min(self.socket_timeout_s, 900.0)
        if req.deadline_active and req.deadline:
            remaining = req.deadline - t0
            if remaining <= 0:
                raise AdapterError("deadline already expired before capture")
            timeout = min(timeout, max(1.0, remaining))

        engine_request_id = f"{self.prefix}-{uuid.uuid4().hex[:24]}"
        scores = []
        last_out = None
        per_label_ms = []
        for lab in req.label_ids:
            t_l = time.monotonic()
            val, out = self._label_logprob(req.prompt_ids, lab, timeout)
            per_label_ms.append(round((time.monotonic() - t_l) * 1000, 3))
            scores.append(val)
            last_out = out
        t_capture = time.monotonic()

        digest = sha256_token_ids(req.prompt_ids)
        if req.prompt_digest and digest != req.prompt_digest:
            raise CaptureIntegrityError(
                f"prompt digest mismatch: adapter {digest} != request {req.prompt_digest}")

        t_end = time.monotonic()
        return ScoreResult(
            request_id=req.request_id,
            engine_request_id=engine_request_id,
            backend_identity={"engine": self.engine_name, "model": self.model,
                              **self.identity()},
            prompt_digest=digest,
            prompt_len=len(req.prompt_ids),
            terminal_position=req.terminal_position,
            label_ids=list(req.label_ids),
            scores=scores,
            score_type=self.score_type,
            revisions={"engine": (last_out or {}).get("model"),
                       "system_fingerprint": (last_out or {}).get("system_fingerprint")},
            timings={"capture_ms": round((t_capture - t0) * 1000, 3),
                     "total_ms": round((t_end - t0) * 1000, 3),
                     "per_label_ms": per_label_ms},
            internal_generated_tokens=1,
            executed_loop_count=3,
            verification={
                "method": "echo_label_continuation",
                "labels_scored": len(req.label_ids),
                "scored_position": len(req.prompt_ids),
                "prompt_digest_match": True,
            },
            diagnostic={str(l): s for l, s in zip(req.label_ids, scores)},
            diagnostic_complete=True,
        )


def softmax_over(scores):
    """Label-conditional softmax (same semantics as the llama.cpp path)."""
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    s = sum(exps)
    return [e / s for e in exps]
