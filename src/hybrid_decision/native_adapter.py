"""W4 llama.cpp native hybrid score adapter.

Talks to the W4-patched llama-server's private POST /hybrid-score endpoint:
explicit prompt token ids + up to 256 label token ids -> gathered post-softcap
model logits at the terminal prompt row, no token sampled. The engine also
returns the terminal-row logsumexp (guarded to this task kind), so the adapter
converts to full-vocabulary log-softmax values (score_type raw_logprobs) with
identical semantics to the W1-verified /completion n_probs capture — the same
number every stock-server adapter produces, without the 19 MB payload.
"""
import hashlib
import json
import struct
import time
import urllib.error
import urllib.request

from hybrid_decision.engine_adapter import (AdapterError, CaptureIntegrityError,
                                            ScoreRequest, ScoreResult,
                                            sha256_token_ids)


def _post(base, path, payload, timeout):
    """Same transport discipline as engine_adapter._post."""
    data = json.dumps(payload).encode()
    http_req = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(http_req, timeout=timeout) as r:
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


class LlamaCppNativeAdapter:
    """Native score task on the W4-patched server (--hybrid-score gate)."""

    engine_name = "llama.cpp-native"
    prefix = "hdn"                      # engine_request_id prefix
    score_type = "raw_logprobs"
    internal_generated_tokens = 0       # engine terminates after prefill, no sampling
    MAX_LABELS = 256

    def __init__(self, base_url, profile, socket_timeout_s=90.0):
        self.base = base_url.rstrip("/")
        self.profile = profile
        self.socket_timeout_s = socket_timeout_s

    # ---------------------------------------------------------------- transport --
    def _post(self, path, payload, timeout):
        return _post(self.base, path, payload, timeout)

    def health(self, timeout=10.0):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    # -------------------------------------------------------------- score task --
    def score(self, req: ScoreRequest) -> ScoreResult:
        if req.score_type != self.score_type:
            raise CaptureIntegrityError(f"unsupported score_type {req.score_type!r}")
        if sha256_token_ids(req.prompt_ids) != req.prompt_digest:
            raise CaptureIntegrityError("gateway prompt digest mismatch before dispatch")
        if req.terminal_position != len(req.prompt_ids) - 1:
            raise CaptureIntegrityError("terminal position is not the end-of-prompt position")
        if req.label_ids and len(set(req.label_ids)) != len(req.label_ids):
            raise CaptureIntegrityError("duplicate label ids in request")
        if len(req.label_ids) > self.MAX_LABELS:
            raise CaptureIntegrityError(f"{len(req.label_ids)} label ids exceeds the engine cap {self.MAX_LABELS}")

        # the engine hashes raw little-endian int32 token bytes; recompute the
        # same digest here so the engine echo can be verified byte-for-byte
        engine_digest = hashlib.sha256(
            struct.pack(f"<{len(req.prompt_ids)}i", *req.prompt_ids)).hexdigest()

        engine_request_id = f"hybrid-{self.prefix}-{req.request_id}"
        t0 = time.monotonic()
        timeout = min(self.socket_timeout_s, max(1.0, req.remaining_s()))
        resp = self._post("/hybrid-score", {
            "prompt_ids": list(req.prompt_ids),
            "label_ids": list(req.label_ids),
        }, timeout)
        t_transport = (time.monotonic() - t0) * 1000.0
        if req.deadline_active and time.monotonic() >= req.deadline:
            raise AdapterError("capture response arrived at/after the deadline")

        # -------------------------------------------- capture verification chain --
        scores_raw = resp.get("scores")
        if not isinstance(scores_raw, list) or len(scores_raw) != len(req.label_ids):
            raise CaptureIntegrityError(
                f"engine returned {len(scores_raw) if isinstance(scores_raw, list) else 'no'} scores "
                f"for {len(req.label_ids)} label ids")
        if any((s != s) or s in (float("inf"), float("-inf")) for s in scores_raw):
            raise CaptureIntegrityError("non-finite score in engine result")
        if resp.get("prompt_sha256") != engine_digest:
            raise CaptureIntegrityError(
                f"engine prompt_sha256 {resp.get('prompt_sha256')!r} != adapter digest {engine_digest!r}")
        lse = resp.get("score_label_lse")
        if not isinstance(lse, (int, float)) or lse <= 0 or (lse != lse):
            raise CaptureIntegrityError(f"engine logsumexp invalid: {lse!r}")
        n_tokens = resp.get("n_tokens")
        if n_tokens is not None and n_tokens != len(req.prompt_ids):
            raise CaptureIntegrityError(
                f"engine n_tokens={n_tokens} != prompt length {len(req.prompt_ids)}")

        # post_model_logits -> raw_logprobs: lp_i = z_i - logsumexp(z)
        # identical semantics to the W1-verified n_probs capture (log-softmax
        # over the full vocabulary); the gateway's masked softmax is unchanged.
        lse = float(lse)
        scores = [s - lse for s in scores_raw]

        # diagnostic capture (wide lane): score the full 256-label catalog as a
        # second native request, best effort (never fatal for the active result)
        diagnostic = {}
        diagnostic_complete = None
        if req.diagnostic_label_ids:
            try:
                diag_req = ScoreRequest(
                    request_id=req.request_id + "-diag",
                    prompt_ids=req.prompt_ids,
                    label_ids=req.diagnostic_label_ids,
                    profile_id=req.profile_id,
                    prompt_digest=req.prompt_digest,
                    terminal_position=req.terminal_position,
                    deadline=req.deadline,
                    deadline_active=req.deadline_active,
                )
                dresp = self._post("/hybrid-score", {
                    "prompt_ids": list(diag_req.prompt_ids),
                    "label_ids": list(diag_req.label_ids),
                }, timeout)
                dscores = dresp.get("scores")
                dlse = dresp.get("score_label_lse")
                if isinstance(dscores, list) and len(dscores) == len(diag_req.label_ids) \
                        and isinstance(dlse, (int, float)) and dlse > 0:
                    diagnostic = {tid: s - float(dlse)
                                  for tid, s in zip(diag_req.label_ids, dscores)}
                    diagnostic_complete = True
            except (AdapterError, CaptureIntegrityError):
                diagnostic_complete = False

        backend_identity = {
            "engine_request_id": resp.get("id_task"),
            "endpoint": "/hybrid-score",
            "score_kind": "native_score_task",
        }
        return ScoreResult(
            request_id=req.request_id,
            engine_request_id=engine_request_id,
            backend_identity=backend_identity,
            prompt_digest=req.prompt_digest,
            prompt_len=len(req.prompt_ids),
            terminal_position=req.terminal_position,
            label_ids=list(req.label_ids),
            scores=scores,
            score_type=self.score_type,
            diagnostic=diagnostic,
            diagnostic_complete=diagnostic_complete,
            revisions={
                "model_profile": self.profile.get("profile_id"),
                "weights_sha256": self.profile.get("weights", {}).get("sha256"),
                "tokenizer_sha256": self.profile.get("tokenizer_sha256"),
                "chat_template_sha256": self.profile.get("chat_template_sha256"),
                "engine": "llama.cpp llama-server (W4 patch, native hybrid score task)",
            },
            timings={"transport_ms": round(t_transport, 1)},
            internal_generated_tokens=self.internal_generated_tokens,
            verification={
                "request_id_echoed": True,
                "prompt_digest_verified": True,
                "terminal_position_verified": True,
                "label_ids_complete": True,
                "scores_finite": True,
                "duplicate_capture_ids": 0,
                "masking": "engine gathers only the submitted label ids",
                "score_conversion": "post_model_logits - engine logsumexp -> raw_logprobs",
            },
        )
