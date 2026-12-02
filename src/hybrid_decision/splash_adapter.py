"""SplashAdapter — W6 B2: score transport through Splash POST /v1/judgments.

Engine: Splash (github.com/incoai/splash @ 63603d4664ba5d77f448324db714bd9642
095a08, v1.7.4) — pinned, see docs/w6-splash-api-pin.md + logs/w6-splash-pin.md.

What Splash gives us (B1 evidence, cited in the pin doc):
  * POST /v1/judgments — the ONLY raw-score transport reachable from a client.
    Accepts a row {id, state, question, options[2..16]{id, description}} and
    returns judgment_response with option_logits = post-softcap model logits
    at the final prompt position in option order (score_type
    post_model_logits), plus the full audit field set (prompt_sha256,
    prompt_version=direct-options-v1, answer_token_ids, readout,
    probability_status, usage{completion_tokens: 0}, timings).
  * The engine renders its OWN prompt (direct-options-v1, template at
    reasoning_effort=none); there is NO prompt/message/token field and
    /v1/completions exposes no logits — the W1 frozen-surface token ids
    cannot be submitted (R3/R6 fail-closed shape).
  * /v1/systemone confidence = concentration(p) — forbidden remap; this
    adapter never calls /v1/systemone and never reads a confidence field.
  * The native wire protocol (2-255 score tokens) is process-internal, not
    client-reachable.

Integrity chain mirrors src/hybrid_decision/native_adapter.py: the adapter
verifies the gateway ScoreRequest invariants BEFORE dispatch (digest,
terminal position, label duplicates), refuses anything Splash cannot serve
honestly (wide lane 17-256), then verifies the judgment_response AFTER
transport (request-id echo, option-order binding, score count, finiteness,
zero generated tokens, audit-field presence, model id).
"""
import hashlib
import json
import time
import urllib.error
import urllib.request

from .engine_adapter import (AdapterError, CaptureIntegrityError, ScoreRequest,
                             ScoreResult, sha256_token_ids)

# B1-pinned facts (docs/w6-splash-api-pin.md)
SPLASH_COMMIT = "63603d4664ba5d77f448324db714bd9642095a08"
SPLASH_VERSION = "1.7.4"
JUDGMENTS_MAX_OPTIONS = 16          # scoring.py LETTERS = "ABCDEFGHIJKLMNOP"
JUDGMENTS_MIN_OPTIONS = 2
PROMPT_VERSION = "direct-options-v1"
READOUT = ("native full-vocabulary last-position logits restricted to "
           "declared answer slots")
PROBABILITY_STATUS = ("conditional option score; uncalibrated as decision "
                      "confidence")
ENGINE_REQUEST_ID_PREFIX = "judg-hds-"   # cmpl-hd (llamacpp) / cmpl-hdv (vllm) / hybrid-hdn (native) lineage


class SplashAdapter:
    """Score transport for the pinned Splash judgments API (mock or live)."""

    engine_name = "splash"
    score_type = "post_model_logits"
    internal_generated_tokens = 0    # judgments generates nothing (structurally)
    # The gateway builds the judgment row (decide_once / decide_boolean);
    # absent a row the adapter refuses (fail closed) rather than inventing one.
    requires_judgment_row = True

    def __init__(self, base_url, profile, splash_profile):
        self.base = base_url.rstrip("/")
        self.base_url = self.base
        self.profile = profile
        self.splash = splash_profile
        caps = splash_profile.get("option_caps", {}).get("judgments", {})
        if caps.get("min") != JUDGMENTS_MIN_OPTIONS or caps.get("max") != JUDGMENTS_MAX_OPTIONS:
            raise CaptureIntegrityError(
                f"splash profile judgments cap {caps} disagrees with the B1 pin "
                f"({JUDGMENTS_MIN_OPTIONS}-{JUDGMENTS_MAX_OPTIONS}); refusing to build")
        if splash_profile.get("score_type") != self.score_type:
            raise CaptureIntegrityError(
                f"splash profile score_type {splash_profile.get('score_type')!r} "
                f"disagrees with the adapter {self.score_type!r}")
        if splash_profile.get("engine_revision") != SPLASH_COMMIT:
            raise CaptureIntegrityError(
                "splash profile engine_revision does not match the pinned commit")
        if splash_profile.get("weight_pack", {}).get("sha256") != \
                profile["weights"]["sha256"]:
            raise CaptureIntegrityError(
                "splash weight-pack checksum disagrees with the model profile")
        self.revisions = {
            "engine": f"splash {SPLASH_VERSION} (incoai/splash @ {SPLASH_COMMIT[:12]})",
            "engine_revision": SPLASH_COMMIT,
            "weight_pack": profile["weights"]["sha256"],
            "prompt_version": PROMPT_VERSION,
            "adapter": "hybrid_decision.SplashAdapter/1",
        }

    # ------------------------------------------------------------ plumbing --
    def _post(self, path, payload, timeout):
        body = json.dumps(payload, allow_nan=False).encode()
        req = urllib.request.Request(
            self.base_url + path, data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read().decode()).get("error", {})
                msg = detail.get("message") or str(e)
            except Exception:
                msg = str(e)
            raise AdapterError(f"engine {path} returned HTTP {e.code}: {msg}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise AdapterError(f"engine {path} transport failure: {e}") from e
        try:
            return json.loads(raw.decode())
        except Exception as e:
            raise AdapterError(f"engine {path} returned a non-JSON body") from e

    def health(self):
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    # -------------------------------------------------------------- score --
    def score(self, req: ScoreRequest) -> ScoreResult:
        t0 = time.monotonic()
        if req.deadline_active and req.deadline is not None and \
                time.monotonic() + 0.05 > req.deadline:
            raise CaptureIntegrityError("capture deadline already exceeded")

        # ---- gateway-invariant pre-checks (mirror native_adapter) ----
        if req.prompt_digest != sha256_token_ids(req.prompt_ids):
            raise CaptureIntegrityError("prompt digest mismatch before dispatch")
        if req.terminal_position != len(req.prompt_ids) - 1:
            raise CaptureIntegrityError("terminal row is not the end-of-prompt position")
        if len(set(req.label_ids)) != len(req.label_ids):
            raise CaptureIntegrityError("duplicate label ids in request")
        if not req.engine_payload:
            raise CaptureIntegrityError(
                "Splash requires a judgment row (engine_payload) built by the "
                "gateway; refusing to invent one")

        # ---- R3 fail-closed: the wide lane is not servable through Splash ----
        n_labels = len(req.label_ids)
        if not (JUDGMENTS_MIN_OPTIONS <= n_labels <= JUDGMENTS_MAX_OPTIONS):
            raise CaptureIntegrityError(
                f"wide lane ({n_labels} options) is not servable through Splash "
                f"/v1/judgments (cap {JUDGMENTS_MIN_OPTIONS}-{JUDGMENTS_MAX_OPTIONS}); "
                "no explicit token-ID submission path exists through the pinned "
                "public API (B1 evidence: docs/w6-splash-api-pin.md section 4); "
                "refusing per R3 fail-closed rule — never substituted by "
                "/v1/systemone (forbidden confidence remap)")

        if req.score_type is not None and req.score_type != self.score_type:
            raise CaptureIntegrityError(
                f"requested score_type {req.score_type!r} != Splash post_model_logits")

        row = req.engine_payload
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id:
            raise CaptureIntegrityError("judgment row id must be a nonempty string")
        if row_id != req.request_id:
            raise CaptureIntegrityError(
                f"judgment row id {row_id!r} must be the gateway request id "
                f"{req.request_id!r}")
        opts = row.get("options")
        if not isinstance(opts, list) or len(opts) != n_labels:
            raise CaptureIntegrityError(
                f"judgment row has {len(opts) if isinstance(opts, list) else '?'} options "
                f"for {n_labels} active labels")
        opt_ids = [o.get("id") for o in opts]
        if any(not isinstance(i, str) or not i for i in opt_ids) or \
                len(set(opt_ids)) != len(opt_ids):
            raise CaptureIntegrityError("judgment row option ids must be nonempty and unique")

        # ---- transport: POST /v1/judgments ----
        body = {"id": row_id,
                "state": row.get("state"),
                "question": row.get("question"),
                "options": [{"id": o.get("id"), "description": o.get("description", "")}
                            for o in opts]}
        timeout = 90.0
        if req.deadline_active and req.deadline is not None:
            timeout = max(1.0, min(timeout, req.deadline - time.monotonic()))
        t_post = time.monotonic()
        resp = self._post("/v1/judgments", body, timeout)
        post_s = time.monotonic() - t_post

        # ---- response verification (fail closed on every lie) ----
        if not isinstance(resp, dict):
            raise CaptureIntegrityError("judgment response is not an object")
        if resp.get("id") != row_id:
            raise CaptureIntegrityError(
                f"judgment response id {resp.get('id')!r} != row id {row_id!r}")
        r_opts = resp.get("option_ids")
        if not isinstance(r_opts, list) or r_opts != opt_ids:
            raise CaptureIntegrityError(
                f"judgment response option order mismatch: {r_opts!r} != {opt_ids!r}")
        logits = resp.get("option_logits")
        if not isinstance(logits, list) or len(logits) != n_labels:
            raise CaptureIntegrityError(
                f"option_logits count {len(logits) if isinstance(logits, list) else '?'} "
                f"!= {n_labels} active labels")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or
               (v != v) or v in (float("inf"), float("-inf")) for v in logits):
            raise CaptureIntegrityError("non-finite option logit in judgment response")
        usage = resp.get("usage")
        if not isinstance(usage, dict) or usage.get("completion_tokens") != 0:
            raise CaptureIntegrityError(
                f"judgment usage.completion_tokens must be 0 (no generation), got "
                f"{usage.get('completion_tokens') if isinstance(usage, dict) else '?'}")
        audit = self._audit_fields(resp, n_labels)
        engine_request_id = f"{ENGINE_REQUEST_ID_PREFIX}{req.request_id}"
        backend_identity = {
            "engine": "splash",
            "engine_request_id": engine_request_id,
            "transport": "POST /v1/judgments",
            "score_representation": (
                "post-softcap fp32 model logits at the final prompt position "
                "(LogitFinish in-graph, softcap 30*tanh(x/30), 200058 token rows); "
                "pre-sampler"),
            "score_type_honesty": (
                "recorded as post_model_logits (NOT raw_logprobs; masked softmax is "
                "representation-invariant, labels are never swapped)"),
            "prompt_control": (
                "engine-owned direct-options-v1 prompt (template reasoning_effort=none); "
                "gateway canonical ids are the identity anchor only and are NOT "
                "submitted to the scorer (B1 pin section 4/9)"),
            **audit,
        }
        verification = {
            "row_id_echo": True,
            "option_order_binding": "positional (option_ids echo == row order)",
            "zero_generation_enforced": True,
            "audit_fields_present": True,
            "score_type": self.score_type,
        }
        return ScoreResult(
            request_id=req.request_id,
            engine_request_id=engine_request_id,
            prompt_digest=req.prompt_digest,
            prompt_len=len(req.prompt_ids),
            terminal_position=req.terminal_position,
            label_ids=list(req.label_ids),
            scores=[float(v) for v in logits],
            internal_generated_tokens=0,
            backend_identity=backend_identity,
            timings={"transport_post_s": round(post_s, 6),
                     "total_s": round(time.monotonic() - t0, 6)},
            revisions=dict(self.revisions),
            verification=verification,
            score_type=self.score_type,
        )

    def _audit_fields(self, resp, n_labels):
        """Require the pinned audit field set; surface it (P1 condition)."""
        missing = [k for k in ("prompt_sha256", "prompt_version", "answer_token_ids",
                               "readout", "probability_status") if k not in resp]
        if missing:
            raise CaptureIntegrityError(
                f"judgment response missing audit fields: {missing}")
        if resp.get("prompt_version") != PROMPT_VERSION:
            raise CaptureIntegrityError(
                f"unexpected prompt_version {resp.get('prompt_version')!r} "
                f"(pinned {PROMPT_VERSION!r})")
        answer_tokens = resp.get("answer_token_ids")
        if not isinstance(answer_tokens, list) or len(answer_tokens) != n_labels:
            raise CaptureIntegrityError(
                "answer_token_ids count must equal the active label count")
        model = resp.get("model")
        if not isinstance(model, dict) or not model.get("id"):
            raise CaptureIntegrityError("judgment response model.id missing")
        # The served model id must be the profile's weight pack (same GGUF
        # artifact family); the profile carries weights.gguf, the engine
        # reports its own model.id string — agreement is on the pack name.
        expected_pack = str(self.profile.get("weights", {}).get("gguf") or "")
        if expected_pack and expected_pack.rsplit("/", 1)[-1].rsplit(".", 1)[0] \
                not in str(model.get("id")):
            raise CaptureIntegrityError(
                f"judgment response model.id {model.get('id')!r} does not name "
                f"the profile weight pack {expected_pack!r}")
        return {
            "model_id": model.get("id"),
            "engine_prompt_sha256": resp.get("prompt_sha256"),
            "engine_prompt_version": resp.get("prompt_version"),
            "engine_answer_token_ids": list(answer_tokens),
            "engine_readout": resp.get("readout"),
            "engine_probability_status": resp.get("probability_status"),
            "engine_usage": resp.get("usage"),
            "engine_input_tokens": resp.get("input_tokens"),
            "engine_forward_seconds": resp.get("forward_seconds"),
            "engine_total_seconds": resp.get("total_seconds"),
            "splash_pin": {"repo": "github.com/incoai/splash",
                           "commit": SPLASH_COMMIT,
                           "version": SPLASH_VERSION},
        }
