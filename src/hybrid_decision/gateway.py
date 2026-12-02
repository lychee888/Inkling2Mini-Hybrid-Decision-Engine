"""Core typed-decision gateway logic (handoff §5 module 1: compatibility gateway).

Owns: endpoint validation, lane dispatch (letters / boolean bridge / wide),
option ordering and tie rules, masked softmax, legacy confidence, request
identity + prompt-metadata verification before any probabilities are returned,
audit response assembly. Never owns GPU kernels, transport, or model internals.

Preserved QFN semantics (ref/qfn-runtime/configs_protocol.json + docs_api.md):
- p_i = exp(z_i - max z) / sum_j exp(z_j - max z), float64 accumulation
- ties keep the FIRST active option
- legacy confidence = (p_max - 1/n) / (1 - 1/n)   [compat statistic, not calibration]
- boolean bridge A=false, B=true; noul returns p_true + false/true map
- oversized inputs rejected, never truncated
- capture integrity: missing / stale / partial / ambiguous / NaN / inf -> fail, no probs
- typed_output_tokens = 0

W7-B3 confidence_status promotion (scope §3.4; G-W7-04):
- legacy `confidence` keeps the EXACT legacy formula (p_max - 1/n)/(1 - 1/n)
  and meaning — a compat statistic, never reinterpreted (handoff §509-510)
- NEW calibrated fields appear IFF a covering calibrator applied:
  `calibrated_probability` (calibrated p_max; score-kind k=6 additionally
  carries the full calibrated vector under `calibrated_probabilities`),
  `confidence_status: "calibrated/<cal-id>"`, `adaptation.calibrated_confidence:
  true`, and `calibrator: {id, key, artifact_sha256, ...}` provenance
- every miss (missing artifact, key mismatch, artifact hash mismatch,
  malformed fit, unissued key) FAILS CLOSED to the uncalibrated response —
  never a partial or guessed calibration (src/hybrid_decision/calibration.py)
- noul: the fitted p_true calibrator exists (cal-v1-noul-k2-iq4nl) but noul
  promotion is a recorded CHIEF DECISION POINT (scope §3.4 clause 5 / R9) —
  Tier-1 default = noul responses UNCHANGED (W2 QFN no-invented-field
  contract stands; calibration.NOUL_PROMOTION_RATIFIED stays False)
- application is pure arithmetic on the captured vectors — deterministic,
  no engine re-calls (scope §3.4 clause 6)
"""
import hashlib
import json
import time
import uuid

from . import calibration as calibration_mod
from . import profile as profile_mod
from .engine_adapter import (AdapterError, CaptureIntegrityError, ScoreRequest,
                             sha256_token_ids)

# ------------------------------------------------------------------ limits --
MAX_BODY_BYTES = 262144
MAX_STATE_CHARS = 32768
MAX_QUESTION_CHARS = 4096
MAX_DESCRIPTION_CHARS = 2048
MAX_KEY_CHARS = 64
MAX_TOTAL_CHARS = 96000
MAX_QUESTIONS = 32
MAX_CONCURRENCY = 8
MIN_OPTIONS = 2
MAX_OPTIONS = 256
LETTERS_MAX = 16                  # letters lane upper bound (2..16)
SUM_TOLERANCE = 1e-6              # QFN masked_probability_sum_fp32 abs tolerance

ERROR_KINDS = {
    400: "bad_request",
    422: "schema_violation",
    429: "typed_concurrency_full",
    502: "backend_error",
    503: "backend_unavailable",
    504: "deadline_exceeded",
}

# W7-B3 §3.4: calibrator-key engine components per served adapter (§3.3 — the
# fit consumed llamacpp stock captures; transfer to other families is measured
# per logs/w7-calib-transfer-*.json, keys-or-not-keys; B2 measured letters
# stock keys NOT valid on :8892 native and :8896 unreachable, so no other
# family maps to a stock key here — fail closed by absence).
ADAPTER_FAMILY_BY_NAME = {
    "llamacpp": "llamacpp",
}
CALIBRATION_UNCALIBRATED = "uncalibrated"


class HTTPError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class ConcurrencyFull(HTTPError):
    pass


class DeadlineExceeded(HTTPError):
    pass


# ---------------------------------------------------------------- surfaces --
def render_letters_block(state, question, options):
    """Frozen surface body — byte-identical to W1 rs.render_letters_block."""
    lines = ["[kind] choice"]
    if state:
        lines.append(f"[state] {state}")
    lines.append(f"[question] {question}")
    lines.append("[options]")
    for i, o in enumerate(options):
        letter = chr(ord("A") + i)
        desc = o["description"] if isinstance(o, dict) else str(o)
        lines.append(f"{letter}. {desc}")
    return "\n".join(lines)


def surface_messages(state, question, options):
    """Frozen surface inkling_answer_suffix-v1 (profiles/inkling2-mini/surface.json).

    Question block ends with an 'Answer:' line inside the user turn; scored
    position is the next token inside an assistant text block
    (<|message_model|><|content_text|>, trailing space token 220 stripped).
    Never relies on whitespace tokens surviving (W1 issue 3).
    """
    block = render_letters_block(state, question, options)
    messages = [
        {"role": "user", "content": block + "\nAnswer:"},
        {"role": "assistant", "content": " "},
    ]
    mode = {"add_generation_prompt": False, "continue_final_message": "content"}
    return messages, mode


def strip_trailing_space_ids(ids):
    """Drop the template's assistant-continuation space token (id 220)."""
    if ids and ids[-1] == 220:
        ids = ids[:-1]
    return ids


def _engine_canonical_ids(adapter, body):
    """Engine-specific canonical prompt ids for a rendered surface body.

    body already carries messages + template mode + chat_template_kwargs.
    Two engine families:
      - llama.cpp: /apply-template then /tokenize (W1-verified byte path);
      - vLLM (and any adapter that owns rendering): the adapter exposes
        render_canonical_ids(body) — vLLM applies the same chat template with
        the same kwargs server-side under /tokenize (measured byte-equal to
        the llama.cpp render on the frozen surface, W3 report §2).
    """
    fn = getattr(adapter, "render_canonical_ids", None)
    if fn is not None:
        return list(fn(body))
    rendered = adapter._post("/apply-template", body, 30.0)["prompt"]
    ids = adapter._post("/tokenize", {"content": rendered, "add_special": False,
                                      "parse_special": True}, 30.0)["tokens"]
    return list(ids)


def render_canonical_ids(adapter, profile, state, question, options):
    """Render through the engine's own template, tokenize with parse_special.

    Returns (ids, messages_sha256). The rendered text never passes a second
    chat-template pass; token-array submission on /completion is byte-identical
    (W1 verification 1).
    """
    messages, mode = surface_messages(state, question, options)
    body = dict(messages=messages, **mode)
    if profile.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = profile["chat_template_kwargs"]
    ids = _engine_canonical_ids(adapter, body)
    return ids, hashlib.sha256(json.dumps(messages, sort_keys=True,
                                                ensure_ascii=False).encode()).hexdigest()


# ------------------------------------------------------------------- lanes --
def select_lane(n):
    if not (MIN_OPTIONS <= n <= MAX_OPTIONS):
        raise ValueError(f"n_options={n} outside {MIN_OPTIONS}..{MAX_OPTIONS}")
    return "letters" if n <= LETTERS_MAX else "wide"


def lane_label_ids(n, profile):
    """Ordered active label token ids for the lane; bridge handled separately."""
    lane = select_lane(n)
    if lane == "letters":
        return [profile["letters_token_ids"][chr(ord("A") + i)] for i in range(n)]
    return [profile["wide_label_token_ids"][l] for l in profile["wide_labels"][:n]]


def lane_labels(n, profile):
    lane = select_lane(n)
    if lane == "letters":
        return [chr(ord("A") + i) for i in range(n)]
    return profile["wide_labels"][:n]


def bridge_label_ids(profile, reversed_=False):
    """Boolean bridge: A=false, B=true (QFN protocol.json noul keys order)."""
    b = profile["boolean_token_ids"]
    pair = [b["false"], b["true"]]
    return pair[::-1] if reversed_ else pair


# ------------------------------------------------------- math (QFN exact) --
def masked_softmax(scores, label_ids):
    """Stable masked softmax over the active labels, float64 accumulation.

    Input: full-vocabulary log-softmax values at the scored position
    (score_type raw_logprobs — never relabeled raw_logits). The shared
    normalizer cancels under max-subtraction, so the result is exact.
    Missing / non-finite label values fail the request (no probabilities).
    """
    if len(scores) != len(label_ids):
        raise CaptureIntegrityError("scores/label_ids length mismatch")
    missing = [i for i, s in enumerate(scores) if s is None]
    if missing:
        raise CaptureIntegrityError(f"scores missing at active positions: {missing[:8]}")
    if any((s != s) or s == float("-inf") or s == float("inf") for s in scores):
        raise CaptureIntegrityError("non-finite score at an active label")
    m = max(scores)
    exps = [pow(2.718281828459045235360287, s - m) for s in scores]
    z = sum(exps)
    if not (z > 0.0) or z != z or z == float("inf"):
        raise CaptureIntegrityError("softmax normalizer is not a finite positive number")
    ps = [e / z for e in exps]
    ssum = sum(ps)
    if abs(ssum - 1.0) > SUM_TOLERANCE:
        raise CaptureIntegrityError(f"masked probabilities sum to {ssum!r}, tolerance {SUM_TOLERANCE}")
    return ps


def legacy_confidence(p_max, n):
    """(p_max - 1/n) / (1 - 1/n) — QFN/Jev TypeSafe choice formula.

    W7-B3: this stays the ONLY definition of the legacy `confidence` field.
    Calibration never touches it (handoff §509-510: preserve the legacy field
    and add calibrated_probability rather than changing its meaning).
    """
    return (p_max - 1.0 / n) / (1.0 - 1.0 / n)


# ------------------------------------------------------------- calibration --
def score_kind(options):
    """Score-kind discriminator: the k=6 rubric (options exactly '0'..'5').

    The corpus score kind renders the rubric levels 0-5 as the option keys;
    the fitted key cal-v1-score-k6-iq4nl is pinned to exactly that option
    count + shape ("any option count other than the k=6 rubric levels 0-5"
    is not_valid_for). A plain 6-way choice (e.g. wide-mc n=6) is NOT the
    score kind and stays on the letters bucket — never extrapolate the
    score calibrator onto non-rubric keys.
    """
    return [o["key"] if isinstance(o, dict) else str(o) for o in options] == \
        [str(i) for i in range(6)]


def calibrate_decision(d, registry, adapter_family, surface_id, options):
    """W7-B3: resolve + apply a covering calibrator onto a decision record.

    Resolves over (lane, option-count bucket, engine precision, template) —
    fail-closed to {} on any miss (missing artifact, key mismatch, artifact
    hash mismatch, malformed fit, unissued key; calibration.resolve never
    raises). Application is pure arithmetic on the captured label scores
    (the same raw_logprobs/post_model_logits values the masked softmax
    consumed); determinism: same request -> same calibrated output.

    Mutates `d` in place with the calibrated fields; {} means uncalibrated.
    """
    n = d["n"]
    kind = "score" if score_kind(options) else "choice"
    try:
        cal_id, art, art_sha = calibration_mod.resolve(
            registry, kind, n, adapter_family, surface_id)
        if art is None:
            return {}
        probs = calibration_mod.apply_calibrator(art, d["result"].scores)
        # argmax invariance is structural (monotone maps never re-rank) and is
        # re-asserted here per application: a flip is a bug, never a "win"
        if probs.index(max(probs)) != d["probabilities_list"].index(d["raw_max_probability"]):
            raise calibration_mod.CalibrationError(
                "applied calibration changed the argmax — fail closed")
        d["calibrated_probabilities_list"] = probs
        d["calibrated_probability"] = max(probs)
        d["score_kind_vector"] = kind == "score"   # full-vector contract (k=6)
        d["calibrator"] = calibration_mod.provenance_block(cal_id, art, art_sha)
        return {"cal_id": cal_id, "artifact_sha256": art_sha}
    except Exception as e:        # noqa: BLE001 — every miss is fail-closed
        d.pop("calibrated_probabilities_list", None)
        d.pop("calibrated_probability", None)
        d.pop("score_kind_vector", None)
        d.pop("calibrator", None)
        return {"fail_closed": repr(e)}


# --------------------------------------------------------------- requests --
def validate_choice_request(body, http_body_bytes):
    """QFN /v1/decide validation. Raises HTTPError; never truncates."""
    if http_body_bytes > MAX_BODY_BYTES:
        raise HTTPError(422, "body_too_large", f"body {http_body_bytes} bytes exceeds {MAX_BODY_BYTES}")
    if not isinstance(body, dict):
        raise HTTPError(400, "malformed_request", "request body must be a JSON object")
    unknown = set(body) - {"kind", "state", "question", "options", "thinking", "arm",
                           "seed", "deadline_ms", "model"}
    if unknown:
        raise HTTPError(422, "unknown_field", f"unknown request fields: {sorted(unknown)}")
    kind = body.get("kind")
    if kind not in ("choice", "noul"):
        raise HTTPError(422, "unsupported_kind", f"kind must be choice|noul, got {kind!r}")
    thinking = body.get("thinking", "off")
    if thinking != "off":
        raise HTTPError(422, "thinking_not_off", "typed requests require thinking off")
    arm = body.get("arm", "B0")
    if arm != "B0":
        raise HTTPError(422, "unsupported_arm", "only arm B0 (unchanged base) is served")
    state = body.get("state", "")
    question = body.get("question", "")
    if not isinstance(state, str) or not isinstance(question, str):
        raise HTTPError(422, "type_error", "state and question must be strings")
    if len(state) > MAX_STATE_CHARS:
        raise HTTPError(422, "state_too_long", f"state {len(state)} chars exceeds {MAX_STATE_CHARS}")
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPError(422, "question_too_long",
                        f"question {len(question)} chars exceeds {MAX_QUESTION_CHARS}")
    if kind == "noul":
        if "options" in body:
            raise HTTPError(422, "noul_has_no_options", "noul takes no options")
        return {"kind": "noul", "state": state, "question": question}
    opts = body.get("options")
    if not isinstance(opts, list):
        raise HTTPError(422, "options_missing", "choice requires an options array")
    n = len(opts)
    if n == 0:
        raise HTTPError(422, "choice_no_options", "choice requires at least 2 options")
    if n > MAX_OPTIONS:
        raise HTTPError(422, "choice_too_many_options", f"{n} options exceeds {MAX_OPTIONS}")
    if n < MIN_OPTIONS:
        raise HTTPError(422, "choice_too_few_options", f"{n} options is below {MIN_OPTIONS}")
    keys = []
    total_chars = len(state) + len(question)
    for i, o in enumerate(opts):
        if isinstance(o, dict):
            if set(o) - {"key", "description"}:
                raise HTTPError(422, "unknown_option_field",
                                f"option {i} carries unknown fields: {sorted(set(o) - {'key', 'description'})}")
            key = o.get("key")
            desc = o.get("description")
        elif isinstance(o, str):
            key, desc = o, o
        else:
            raise HTTPError(422, "option_type", f"option {i} must be object or string")
        if not isinstance(key, str) or not key:
            raise HTTPError(422, "empty_key", f"option {i} key must be a nonempty string")
        if len(key) > MAX_KEY_CHARS:
            raise HTTPError(422, "key_too_long", f"option {i} key exceeds {MAX_KEY_CHARS} chars")
        if not isinstance(desc, str):
            raise HTTPError(422, "description_type", f"option {i} description must be a string")
        if len(desc) > MAX_DESCRIPTION_CHARS:
            raise HTTPError(422, "description_too_long",
                            f"option {i} description exceeds {MAX_DESCRIPTION_CHARS} chars")
        if "\n" in desc:
            raise HTTPError(422, "multiline_description",
                            f"option {i} description must be a single line")
        keys.append(key)
        total_chars += len(key) + len(desc)
    if len(set(keys)) != len(keys):
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        raise HTTPError(422, "duplicate_keys", f"duplicate option keys: {dupes[:8]}")
    if total_chars > MAX_TOTAL_CHARS:
        raise HTTPError(422, "total_too_long", f"total typed content {total_chars} exceeds {MAX_TOTAL_CHARS}")
    dl = body.get("deadline_ms")
    if dl is not None and (not isinstance(dl, (int, float)) or isinstance(dl, bool) or dl <= 0):
        raise HTTPError(422, "deadline_ms_invalid", "deadline_ms must be a positive number")
    return {"kind": "choice", "state": state, "question": question,
            "options": [{"key": keys[i], "description":
                         (opts[i]["description"] if isinstance(opts[i], dict) else opts[i])}
                        for i in range(n)],
            "deadline_ms": dl}


def mint_request_id(lane, n):
    """Gateway mints the id; caller-supplied ids are never accepted (QFN wide rule)."""
    return f"{lane}-{n}-{uuid.uuid4()}"


def judgment_row(request_id, state, question, options):
    """W6 B3: build the Splash /v1/judgments row from a typed request.

    Row shape is pinned (docs/w6-splash-api-pin.md section 2): {id, state,
    question, options[{id, description}]}. The row id IS the gateway request
    id (echoed back and verified); option ids are the caller's keys in order,
    so the response's option_ids echo binds logits to keys positionally.
    The engine validates state/question as nonempty — empty strings would 400
    upstream, so the adapter surfaces that as a backend error (never silently
    rewrites client content).
    """
    return {
        "id": request_id,
        "state": state,
        "question": question,
        "options": [{"id": o["key"], "description": o["description"]}
                    for o in options],
    }


def validate_body_bytes(http_body_bytes):
    if http_body_bytes > MAX_BODY_BYTES:
        raise HTTPError(422, "body_too_large",
                        f"body {http_body_bytes} bytes exceeds {MAX_BODY_BYTES}")


# ------------------------------------------------------------- decision ----
def verify_result_identity(req, result, profile, catalog_digest):
    """Request-identity + prompt-metadata verification BEFORE any probabilities.

    QFN: "Validate request identity, prompt hash, final row, catalog and
    tokenizer before returning a result. Missing, stale, partial, ambiguous,
    NaN or infinite scores fail the request." Any mismatch is fail-closed.
    """
    if result.request_id != req.request_id:
        raise CaptureIntegrityError(
            f"request identity mismatch: engine echoed {result.request_id!r}, sent {req.request_id!r}")
    if result.prompt_digest != req.prompt_digest:
        raise CaptureIntegrityError(
            f"prompt digest mismatch: adapter {result.prompt_digest!r} != gateway {req.prompt_digest!r}")
    if result.prompt_len != len(req.prompt_ids):
        raise CaptureIntegrityError("prompt length mismatch between gateway and adapter")
    if result.terminal_position != len(req.prompt_ids) - 1:
        raise CaptureIntegrityError("terminal row is not the end-of-prompt position")
    # W6 B3: Splash scores post-softcap model logits (post_model_logits, B1 pin
    # section 5) — the second handoff §5 representation, interchangeable for the
    # masked softmax (the shared normalizer cancels) but NEVER relabeled
    # raw_logprobs. Accept exactly these two; anything else fails closed.
    if result.score_type not in ("raw_logprobs", "post_model_logits"):
        raise CaptureIntegrityError(f"unknown score type {result.score_type!r}")
    if len(result.scores) != len(req.label_ids):
        raise CaptureIntegrityError("partial capture: score count != active label count")
    if result.label_ids != list(req.label_ids):
        raise CaptureIntegrityError("adapter returned a different label ordering")
    if profile_mod.catalog_digest(profile) != catalog_digest:
        raise CaptureIntegrityError("catalog digest changed between dispatch and readout")
    # integrity flags recomputed from the result itself (not trusted blindly)
    if any((s != s) or s in (float("inf"), float("-inf")) for s in result.scores):
        raise CaptureIntegrityError("non-finite score in result")
    if len(set(result.label_ids)) != len(result.label_ids):
        raise CaptureIntegrityError("duplicate label ids in result")


def decide_once(adapter, profile, state, question, options, deadline=None,
                deadline_active=False, request_id=None, registry=None,
                adapter_family=None):
    """One typed decision, any lane. Returns the internal decision record.

    Chain: validate lane/catalog -> render canonical ids (engine template,
    parse_special, trailing space stripped) -> ScoreRequest with gateway-digest
    -> adapter score task -> identity verification -> masked softmax ->
    response payload. Failures above raise; caller maps to HTTP errors.

    W7-B3 §3.4: `registry` (calibration.CalibratorRegistry or None) gates the
    confidence_status promotion; None keeps the legacy uncalibrated decision
    record byte-compatible with W2. `adapter_family` is the served adapter
    family key (gateway.ADAPTER_FAMILY_BY_NAME) used for the calibrator
    key's engine_family/precision components.
    """
    n = len(options)
    lane = select_lane(n)
    label_ids = lane_label_ids(n, profile)
    labels = lane_labels(n, profile)
    # Options may be plain strings (frozen dev-v1 convention; the W1 scorer
    # and validate_choice_request both accept this shape): key == description.
    options = [{"key": o, "description": o} if isinstance(o, str) else o
               for o in options]
    keys = [o["key"] for o in options]
    request_id = request_id or mint_request_id(lane, n)

    ids, messages_sha = render_canonical_ids(adapter, profile, state, question, options)
    ids = strip_trailing_space_ids(ids)

    # Wide lane: also gather the full 256-label catalog mass for the answer-surface
    # diagnostic (handoff §6.3 — low catalog mass reveals an invalid surface even
    # when the masked result looks confident). Diagnostic ids are a superset that
    # includes the active labels, so capture stays fail-closed on the active set.
    diagnostic_ids = []
    if lane == "wide":
        diagnostic_ids = [profile["wide_label_token_ids"][l] for l in profile["wide_labels"]]
        if set(label_ids) - set(diagnostic_ids):
            raise CaptureIntegrityError("active labels outside the diagnostic catalog")

    req = ScoreRequest(
        request_id=request_id,
        prompt_ids=ids,
        label_ids=label_ids,
        profile_id=profile["profile_id"],
        prompt_digest=sha256_token_ids(ids),
        terminal_position=len(ids) - 1,
        catalog_digest=profile_mod.catalog_digest(profile),
        diagnostic_label_ids=diagnostic_ids,
        deadline=deadline,
        deadline_active=deadline_active,
    )
    # W6 B3: Splash scores the judgment row (its own engine-owned prompt); the
    # canonical ids above remain the gateway identity anchor. Other adapters
    # ignore engine_payload. The honest score-type request comes from the
    # adapter itself (Splash = post_model_logits, llamacpp/vLLM = raw_logprobs).
    if getattr(adapter, "requires_judgment_row", False):
        req.engine_payload = judgment_row(request_id, state, question, options)
        req.score_type = getattr(adapter, "score_type", req.score_type)
    result = adapter.score(req)
    verify_result_identity(req, result, profile, req.catalog_digest)

    ps = masked_softmax(result.scores, result.label_ids)
    p_max = max(ps)
    idx = ps.index(p_max)               # ties keep the FIRST active option
    label_mass = None
    catalog_p = None
    if lane == "wide" and result.diagnostic:
        import math
        dvals = [result.diagnostic[t] for t in diagnostic_ids]
        if any((v != v) or v == float("inf") for v in dvals):
            raise CaptureIntegrityError("non-finite diagnostic label logprob")
        catalog_p = [math.exp(v) for v in dvals]   # exp never overflows: lp <= 0
        label_mass = sum(catalog_p)
    d = {
        "request_id": req.request_id,
        "lane": lane,
        "n": n,
        "keys": keys,
        "labels": labels,
        "label_ids": result.label_ids,
        "probabilities": dict(zip(keys, ps)),
        "probabilities_list": ps,       # option order (calibration input echo)
        "selected": keys[idx],
        "selected_label": labels[idx],
        "raw_max_probability": p_max,
        "confidence": legacy_confidence(p_max, n),
        "messages_sha256": messages_sha,
        "prompt_ids": ids,
        "result": result,
        "score_type": result.score_type,
        "label_mass": label_mass,
        "catalog_probabilities": catalog_p,
    }
    # W7-B3 §3.4: resolve + apply a covering calibrator (fail-closed to
    # uncalibrated on every miss; registry None -> uncalibrated). Pure
    # arithmetic on the captured scores — no engine re-calls.
    if registry is not None:
        calibrate_decision(d, registry, adapter_family, profile_mod.FROZEN_SURFACE,
                           options)
    return d


def decide_boolean(adapter, profile, state, question, deadline=None,
                   deadline_active=False, request_id=None):
    """Boolean bridge: false/true label readout (QFN noul mechanism, W1 lanes)."""
    b = profile["boolean_token_ids"]
    keys = ["false", "true"]
    request_id = request_id or mint_request_id("boolean", 2)
    messages, mode = surface_messages(state, question,
                                      [{"key": "false", "description": "false"},
                                       {"key": "true", "description": "true"}])
    body = dict(messages=messages, **mode)
    if profile.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = profile["chat_template_kwargs"]
    ids = _engine_canonical_ids(adapter, body)
    ids = strip_trailing_space_ids(list(ids))
    req = ScoreRequest(
        request_id=request_id,
        prompt_ids=ids,
        label_ids=bridge_label_ids(profile),
        profile_id=profile["profile_id"],
        prompt_digest=sha256_token_ids(ids),
        terminal_position=len(ids) - 1,
        catalog_digest=profile_mod.catalog_digest(profile),
        deadline=deadline,
        deadline_active=deadline_active,
    )
    # W6 B3: boolean bridge rides the same judgments row (options are the
    # bridge pair, false first — QFN noul order; see judgment_row). The
    # honest score-type request comes from the adapter itself.
    if getattr(adapter, "requires_judgment_row", False):
        req.engine_payload = judgment_row(
            request_id, state, question,
            [{"key": "false", "description": "false"},
             {"key": "true", "description": "true"}])
        req.score_type = getattr(adapter, "score_type", req.score_type)
    result = adapter.score(req)
    verify_result_identity(req, result, profile, req.catalog_digest)
    ps = masked_softmax(result.scores, result.label_ids)
    p_true = ps[1]
    # tie rule: first active option (false) wins on equality
    selected = "false" if ps[0] >= ps[1] else "true"
    return {
        "request_id": req.request_id,
        "lane": "boolean",
        "n": 2,
        "keys": keys,
        "label_ids": result.label_ids,
        "probabilities": dict(zip(keys, ps)),
        "p_true": p_true,
        "selected": selected,
        "selected_label": selected,
        "raw_max_probability": max(ps[0], ps[1]),
        "messages_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True,
                                                    ensure_ascii=False).encode()).hexdigest(),
        "prompt_ids": ids,
        "result": result,
        "score_type": result.score_type,
    }


# -------------------------------------------------------- response bodies --
def _capture_block(d):
    r = d["result"]
    block = {
        "request_id": d["request_id"],
        "engine_request_id": r.engine_request_id,
        "capture_schema": "hybrid_decision.gateway-v1",
        "score_type": d["score_type"],           # raw_logprobs — never raw_logits
        "prompt_token_sha256": r.prompt_digest,
        "prompt_token_sha256_full": "sha256:" + hashlib.sha256(
            json.dumps(list(d["prompt_ids"])).encode()).hexdigest(),
        "n_prompt_tokens": r.prompt_len,
        "terminal_position": r.terminal_position,
        "messages_sha256": d["messages_sha256"],
        "capture_n": len(r.scores),
        "label_ids": r.label_ids,
        "backend_identity": r.backend_identity,
        "timings": r.timings,
        "internal_generated_tokens": r.internal_generated_tokens,
        "executed_loop_count": r.executed_loop_count,
        "revisions": r.revisions,
        "verification": r.verification,
    }
    # W6 B3 (R3/R6 disclosure): when the engine scores its OWN prompt (Splash
    # direct-options-v1) the canonical ids above are the gateway identity
    # anchor only — never claim byte-exact prompt submission.
    if d["score_type"] == "post_model_logits" or \
            r.backend_identity.get("engine") == "splash":
        block["prompt_identity"] = {
            "canonical_ids_submitted": False,
            "engine_prompt_owner": "splash",
            "engine_prompt_version": r.revisions.get("prompt_version"),
            "engine_prompt_sha256": r.backend_identity.get("engine_prompt_sha256"),
            "note": ("the engine renders its own direct-options-v1 prompt from the "
                     "typed row; the gateway canonical ids are the identity anchor, "
                     "not the scored prompt (B1 pin sections 4/9)"),
        }
    return block


def _usage_block(d):
    return {
        "typed_output_tokens": 0,
        "internal_generated_tokens": d["result"].internal_generated_tokens,
        "completion_text_returned": False,
    }


def choice_response(d, profile, surface_id, catalog_digest, elapsed_ms, seed=None,
                    wide_only_meta=False):
    """qfn.decide/1 (small) or qfn.decide.wide/1 (wide) shaped payload.

    W7-B3 §3.4 clauses 2-4: the legacy `confidence` field keeps the exact
    legacy formula and semantics; the calibrated fields appear IFF a covering
    calibrator was applied (d carries `calibrated_probability` + `calibrator`).
    """
    n = d["n"]
    wide = d["lane"] == "wide"
    applied = "calibrated_probability" in d      # IFF a covering calibrator applied
    cal_id = d["calibrator"]["id"] if applied else None
    schema = "qfn.decide.wide/1" if wide else "qfn.decide/1"
    out = {
        "schema": schema,
        "kind": "choice",
        "request_id": d["request_id"],
        "probabilities": d["probabilities"],
        "selected": d["selected"],
        "selected_label": d["selected_label"],
        "raw_max_probability": d["raw_max_probability"],
        "jev_confidence": None,
        "confidence": d["confidence"],           # legacy formula, byte-identical
        "confidence_status": (f"calibrated/{cal_id}" if applied else
                              CALIBRATION_UNCALIBRATED),
        "arm": "B0",
        "adaptation": {
            "mode": "wide-labels" if wide else "letters",
            "n_options": n,
            "native_choice_slots": 16,     # fixed legacy lane size (QFN wide contract)
            "slot_vector_used": False,
            "calibrated_confidence": applied,
            "trained_arms": False,
        },
        "model": {
            "profile_id": profile["profile_id"],
            "weights_sha256": profile["weights"]["sha256"],
            "engine": d["result"].revisions.get("engine"),
        },
        "template": {
            "template_id": surface_id,
            "version": surface_id.split("-v")[-1] + "v" if False else "letters-v1"
            if not wide else "wide-v1",
            "messages_sha256": d["messages_sha256"],
            "prompt_token_sha256": d["result"].prompt_digest,
        },
        "catalog": {
            "schema": "hybrid_decision.catalog/1",
            "digest": catalog_digest,
            "n_labels": 256,
            "active_labels": n,
            "labels": d["labels"],
            "active_label_token_ids": d["label_ids"],
        },
        "capture": _capture_block(d),
        "usage": _usage_block(d),
        "timing_ms": round(elapsed_ms, 1),
        "label_mass_diagnostic": None,
    }
    if applied:
        # §3.4 clause 3: calibrated p_max; the score kind carries the full
        # calibrated vector under calibrated_probabilities. Provenance names
        # the calibrator id + artifact sha256 (G-W7-04).
        out["calibrated_probability"] = d["calibrated_probability"]
        if d.get("score_kind_vector"):
            out["calibrated_probabilities"] = dict(zip(d["keys"],
                                                       d["calibrated_probabilities_list"]))
        out["calibrator"] = d["calibrator"]
    if not wide:
        out["label_mass_diagnostic"] = None
        out["slot_probabilities"] = {
            "n_slot_labels": n,
            "slots": {chr(ord("A") + i): d["probabilities"][k]
                      for i, k in enumerate(d["keys"])},
        }
    else:
        out["label_mass_diagnostic"] = {
            "catalog_probability_mass": d.get("label_mass"),
            "note": "sum of full 256-label catalog probabilities at the scored position; "
                    "low mass reveals an invalid answer surface even when the masked "
                    "result looks confident (handoff §6.3).",
        }
    if seed is not None:
        out["seed"] = seed
    return out


def noul_response(d, profile, surface_id, catalog_digest, elapsed_ms):
    """QFN noul shape: p_true + false/true map; no invented confidence field.

    W7-B3 §3.4 clause 5 / R9 decision point (recorded; chief decision pending):
    a fitted noul p_true calibrator EXISTS (cal-v1-noul-k2-iq4nl — assess-half
    ECE 0.308361 -> 0.042152, argmax-invariant, issued by the pre-declared
    criterion) and its key tuple covers the boolean bridge on the stock
    capture path, but promoting calibration into the noul response would add
    a field the W2 QFN contract does not define ("no invented confidence
    field" — noul is a two-option bridge, not a scored choice). Tier-1
    default: noul responses UNCHANGED. Promotion is deferred to the explicit
    chief decision (calibration.NOUL_PROMOTION_RATIFIED stays False); when
    ratified, the path is: resolve cal-v1-noul-k2-iq4nl exactly like a choice
    key, add calibrated_probability (the calibrated p_true) + calibrator
    provenance, flip confidence_status — no other shape change. Until then
    this response stays byte-identical to W2.
    """
    return {
        "schema": "qfn.noul/1",
        "kind": "noul",
        "request_id": d["request_id"],
        "p_true": d["p_true"],
        "probabilities": d["probabilities"],
        "selected": d["selected"],
        "raw_max_probability": d["raw_max_probability"],
        "confidence_status": "absent_unverified_for_noul",
        "jev_confidence": None,
        "arm": "B0",
        "adaptation": {
            "mode": "boolean-bridge",
            "n_options": 2,
            "native_choice_slots": None,
            "slot_vector_used": False,
            "calibrated_confidence": False,
            "trained_arms": False,
        },
        "model": {
            "profile_id": profile["profile_id"],
            "weights_sha256": profile["weights"]["sha256"],
            "engine": d["result"].revisions.get("engine"),
        },
        "template": {
            "template_id": surface_id,
            "version": "letters-v1",
            "messages_sha256": d["messages_sha256"],
            "prompt_token_sha256": d["result"].prompt_digest,
        },
        "catalog": {
            "schema": "hybrid_decision.catalog/1",
            "digest": catalog_digest,
            "bridge": {"false": profile["boolean_token_ids"]["false"],
                       "true": profile["boolean_token_ids"]["true"]},
        },
        "capture": _capture_block(d),
        "usage": _usage_block(d),
        "timing_ms": round(elapsed_ms, 1),
    }
