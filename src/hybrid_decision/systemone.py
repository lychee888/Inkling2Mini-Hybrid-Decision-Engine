"""/v1/systemone — Jev-shaped multi-question endpoint (QFN docs_api.md preserved).

Answers map keyed by question name. Boolean answers carry type + scalar noul
fields and no invented confidence. Choice answers carry type, choice, keyed
probabilities and the legacy choice confidence (p_max - 1/n)/(1 - 1/n).
Multi-question maps share one inflight permit; a failed question fails the
whole request (no partial answers). Choice questions accept 2..256 criteria;
17..256 executes on the wide lane and adds a wide provenance block.
"""
import time

from . import gateway
from .engine_adapter import (AdapterError, CaptureIntegrityError)


def validate_systemone_request(body, http_body_bytes):
    gateway.validate_body_bytes(http_body_bytes)
    if not isinstance(body, dict):
        raise gateway.HTTPError(400, "malformed_request", "request body must be a JSON object")
    unknown = set(body) - {"state", "questions", "model"}
    if unknown:
        raise gateway.HTTPError(422, "unknown_field", f"unknown request fields: {sorted(unknown)}")
    state = body.get("state", "")
    if not isinstance(state, str):
        raise gateway.HTTPError(422, "type_error", "state must be a string")
    if len(state) > gateway.MAX_STATE_CHARS:
        raise gateway.HTTPError(422, "state_too_long",
                                f"state {len(state)} chars exceeds {gateway.MAX_STATE_CHARS}")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise gateway.HTTPError(422, "questions_missing", "questions must be a nonempty map")
    if len(questions) > gateway.MAX_QUESTIONS:
        raise gateway.HTTPError(422, "too_many_questions",
                                f"{len(questions)} questions exceeds {gateway.MAX_QUESTIONS}")
    norm = {}
    for name, q in questions.items():
        if not isinstance(name, str) or not name:
            raise gateway.HTTPError(422, "bad_question_name", "question names must be nonempty strings")
        if not isinstance(q, dict):
            raise gateway.HTTPError(422, "question_type", f"question {name!r} must be an object")
        unknown_q = set(q) - {"type", "instructions", "criteria"}
        if unknown_q:
            raise gateway.HTTPError(422, "unknown_field",
                                    f"question {name!r} carries unknown fields: {sorted(unknown_q)}")
        qtype = q.get("type")
        if qtype not in ("noul", "choice"):
            raise gateway.HTTPError(422, "unsupported_question_type",
                                    f"question {name!r} type must be noul|choice, got {qtype!r}")
        instr = q.get("instructions")
        if not isinstance(instr, str) or not instr:
            raise gateway.HTTPError(422, "instructions_missing", f"question {name!r} needs instructions")
        if len(instr) > gateway.MAX_QUESTION_CHARS:
            raise gateway.HTTPError(422, "question_too_long",
                                    f"question {name!r} exceeds {gateway.MAX_QUESTION_CHARS} chars")
        if qtype == "noul":
            if "criteria" in q:
                raise gateway.HTTPError(422, "noul_has_no_criteria", f"noul question {name!r} takes no criteria")
            norm[name] = {"type": "noul", "instructions": instr}
        else:
            criteria = q.get("criteria")
            if not isinstance(criteria, dict) or not criteria:
                raise gateway.HTTPError(422, "criteria_missing", f"choice question {name!r} needs criteria")
            if len(criteria) < gateway.MIN_OPTIONS:
                raise gateway.HTTPError(422, "choice_too_few_options",
                                        f"question {name!r} has {len(criteria)} criteria (< {gateway.MIN_OPTIONS})")
            if len(criteria) > gateway.MAX_OPTIONS:
                raise gateway.HTTPError(422, "choice_too_many_options",
                                        f"question {name!r} has {len(criteria)} criteria (> {gateway.MAX_OPTIONS})")
            ckeys, descs = [], []
            for k, v in criteria.items():     # JSON objects preserve insertion order
                if not isinstance(k, str) or not k:
                    raise gateway.HTTPError(422, "bad_criterion_key", f"question {name!r} has an empty criterion key")
                if len(k) > gateway.MAX_KEY_CHARS:
                    raise gateway.HTTPError(422, "key_too_long",
                                            f"criterion key {k!r} exceeds {gateway.MAX_KEY_CHARS} chars")
                if not isinstance(v, str):
                    raise gateway.HTTPError(422, "criteria_value_type",
                                            f"question {name!r} criterion {k!r} must be a string description")
                if len(v) > gateway.MAX_DESCRIPTION_CHARS:
                    raise gateway.HTTPError(422, "description_too_long",
                                            f"question {name!r} criterion {k!r} exceeds "
                                            f"{gateway.MAX_DESCRIPTION_CHARS} chars")
                ckeys.append(k)
                descs.append(v)
            if len(set(ckeys)) != len(ckeys):
                raise gateway.HTTPError(422, "duplicate_keys", f"question {name!r} has duplicate criteria")
            total = len(state) + len(instr) + sum(len(k) + len(v) for k, v in zip(ckeys, descs))
            if total > gateway.MAX_TOTAL_CHARS:
                raise gateway.HTTPError(422, "total_too_long",
                                        f"question {name!r} exceeds the {gateway.MAX_TOTAL_CHARS} char budget")
            norm[name] = {"type": "choice", "instructions": instr,
                          "options": [{"key": k, "description": v}
                                      for k, v in zip(ckeys, descs)]}
    return {"state": state, "questions": norm, "model": body.get("model")}


def answer_for(adapter, profile, surface_id, catalog_digest, state, qname, q,
               capture_deadline_s, registry=None, adapter_family=None):
    """One question -> one answer dict. Raises on failure (caller fails the request).

    W7-B3 §3.4 clause 4: choice answers ride the same fail-closed calibration
    path as /v1/decide (calibrated_probability/confidence_status/calibrator
    appear IFF a covering calibrator applied). noul answers keep the W2 QFN
    no-invented-field contract unchanged (scope §3.4 clause 5 — chief
    decision pending; see gateway.noul_response).
    """
    t0 = time.monotonic()
    if q["type"] == "noul":
        d = gateway.decide_boolean(adapter, profile, state, q["instructions"],
                                   deadline=time.monotonic() + capture_deadline_s,
                                   deadline_active=True)
        return {
            "type": "noul",
            "noul": d["p_true"],
            "p_true": d["p_true"],
            "probabilities": d["probabilities"],
            "selected": d["selected"],
            "raw_max_probability": d["raw_max_probability"],
            "request_id": d["request_id"],
            "capture": gateway._capture_block(d),
            "timing_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    options = q["options"]
    n = len(options)
    d = gateway.decide_once(adapter, profile, state, q["instructions"], options,
                            deadline=time.monotonic() + capture_deadline_s,
                            deadline_active=True, registry=registry,
                            adapter_family=adapter_family)
    applied = "calibrated_probability" in d     # IFF a covering calibrator applied
    ans = {
        "type": "choice",
        "choice": d["selected"],
        "confidence": d["confidence"],          # legacy formula, byte-identical
        "probabilities": d["probabilities"],
        "selected_label": d["selected_label"],
        "raw_max_probability": d["raw_max_probability"],
        "confidence_status": (f"calibrated/{d['calibrator']['id']}" if applied
                              else "uncalibrated"),
        "request_id": d["request_id"],
        "capture": gateway._capture_block(d),
        "timing_ms": round((time.monotonic() - t0) * 1000.0, 1),
    }
    if applied:
        ans["calibrated_probability"] = d["calibrated_probability"]
        if d.get("score_kind_vector"):
            ans["calibrated_probabilities"] = dict(zip(d["keys"],
                                                       d["calibrated_probabilities_list"]))
        ans["calibrator"] = d["calibrator"]
    if n > gateway.LETTERS_MAX:
        ans["wide"] = {
            "adaptation": "wide-labels",
            "n_options": n,
            "native_choice_slots": 16,
            "calibrated_confidence": False,
            "catalog_digest": catalog_digest,
            "template_id": surface_id,
            "template_digest": d["messages_sha256"],
            "capture_uuid": d["result"].engine_request_id,
            "prompt_token_sha256": d["result"].prompt_digest,
        }
    return ans


def execute(adapter, profile, surface_id, catalog_digest, body, capture_deadline_s=120.0,
            registry=None, adapter_family=None):
    """Atomic multi-question execution. Returns the full response dict."""
    answers = {}
    for name, q in body["questions"].items():   # deterministic request order
        answers[name] = answer_for(adapter, profile, surface_id, catalog_digest,
                                   body["state"], name, q, capture_deadline_s,
                                   registry=registry, adapter_family=adapter_family)
    return {
        "schema": "qfn.systemone/1",
        "arm": "B0",
        "answers": answers,
        "model": {"profile_id": profile["profile_id"],
                  "engine": adapter.engine_name,
                  "requested_model_field": body.get("model")},
    }


__all__ = ["validate_systemone_request", "execute", "answer_for"]
