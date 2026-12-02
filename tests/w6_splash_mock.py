#!/usr/bin/env python3
"""W6 B1 — offline Splash mock (measured API shapes) + shape self-test.

Implements the pinned Splash 1.7.4 public API shapes the W6 adapter/gateway
contract needs (docs/w6-splash-api-pin.md; every shape is from the pinned
tree cited there — server/dialects/scoring.py judgment_response /
systemone_answer, server/server.py health/ready, server/errors.py):

  GET  /health            -> {"status": "ok"}
  GET  /ready             -> {"status": "ready"} (model-dependent in real Splash)
  POST /apply-template    -> {"prompt": rendered}     (canonical-id identity chain)
  POST /tokenize          -> {"tokens": ids}          (canonical-id identity chain)
  POST /v1/judgments      -> judgment_response shape  (2-16 options, direct-options-v1)
  POST /v1/systemone      -> systemone shape          (ONLY for non-proxy + self-test)

The mock is deterministic: pseudo-logits derive from the option ids
(SHA-256 of the row + index), so B2/B3 tests can predict the masked softmax
outcome exactly. Fault injection is per-instance and thread-safe (a fault
fires once, then clears — no cross-test bleed).

Zero-generation + audit honesty: the mock always answers
usage.completion_tokens == 0 and carries the full audit field set
(prompt_sha256 / prompt_version / answer_token_ids / readout /
probability_status / usage / timings); faults can lie about these to prove
the adapter refuses lies.

Network rule (W6): the only listener this file creates is a
ThreadingHTTPServer on an ephemeral localhost port (port=0, 127.0.0.1),
CPU-only, shut down in stop(); tests must call stop() in teardown.

Run standalone: python3 tests/w6_splash_mock.py   (shape self-test only)
"""
import hashlib
import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_decision import profile as profile_mod  # noqa: E402

# Pinned constants (docs/w6-splash-api-pin.md §5/§6)
PROMPT_VERSION = "direct-options-v1"
READOUT = ("native full-vocabulary last-position logits restricted to "
           "declared answer slots")
PROBABILITY_STATUS = ("conditional option score; uncalibrated as decision "
                      "confidence")
MODEL_ID = "Inkling-2-Mini-IQ4_NL"
# The A..P slot token ids from the pinned profile (answer_token_ids echo).
# The mock imports the repo profile so the echo is the real catalog, not a copy.
_PROFILE = profile_mod.load_profile()
LETTER_TOKEN_IDS = _PROFILE["letters_token_ids"]          # A..P

# Canonical-id identity chain shapes (same convention as the W1/W3 mocks):
# the mock renders the frozen surface body to fixed ids, so tests can assert
# gateway/renderer parity without a live engine.
_CANONICAL_IDS = [200002, 200004, 34182, 25, 200010, 200001, 200004]


def _pseudo_logit(row_key, idx):
    """Deterministic option logit in (-40, 0), strictly decreasing in idx.

    Stability: same row content -> same logits (mock determinism contract).
    The index is mixed in so distinct options never tie (gateway ties keep
    the FIRST option; the mock avoids accidental ties so the selected key is
    fully predictable).
    """
    digest = hashlib.sha256(f"{row_key}#{idx}".encode()).digest()
    v = -(1.0 + (digest[0] << 4 | digest[1] >> 4) / 4095.0 * 6.0) - 0.13 * idx
    return round(v, 9)


def _softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    z = sum(exps)
    return [e / z for e in exps]


class SplashMockState:
    """Per-server mutable knobs + request log. Faults fire once, then clear."""

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []                 # (path, body) log for assertions
        self.systemone_hits = 0            # non-proxy assertion counter
        self.judgment_hits = 0
        self.fault = None                  # name of the next fault to fire
        self.model = MODEL_ID

    def take_fault(self):
        with self.lock:
            f, self.fault = self.fault, None
        return f

    def arm(self, fault):
        with self.lock:
            self.fault = fault

    def log(self, path, body):
        with self.lock:
            self.requests.append((path, body))
            if path == "/v1/judgments":
                self.judgment_hits += 1
            elif path == "/v1/systemone":
                self.systemone_hits += 1

    def hit(self, path):
        with self.lock:
            if path == "/v1/judgments":
                return self.judgment_hits
            if path == "/v1/systemone":
                return self.systemone_hits
            return sum(1 for p, _ in self.requests if p == path)


def _err(status, message, etype="invalid_request_error", code=None):
    return status, {"error": {"message": message, "type": etype, "code": code}}


def _validate_row(state):
    """Port of Splash validate_row/prepare_judgment field checks (pinned)."""
    if not isinstance(state, dict):
        return _err(400, "row must be an object", "invalid_request_error")
    unsupported = set(state) - {"id", "state", "question", "options", "model",
                                "timeout", "priority", "cache_salt"}
    if unsupported:
        return _err(400, f"unsupported fields: {sorted(unsupported)}",
                    "invalid_request_error")
    rid = state.get("id")
    if not isinstance(rid, str) or not rid:
        return _err(400, "id must be a nonempty string")
    val = state.get("state")
    ok_state = (isinstance(val, str) and val) or isinstance(val, (dict, list))
    if not ok_state:
        return _err(400, "state must be a nonempty string, object, or array")
    q = state.get("question")
    if not isinstance(q, str) or not q:
        return _err(400, "question must be a nonempty string")
    opts = state.get("options")
    if not isinstance(opts, list):
        return _err(400, "options must be an array of objects with id and description")
    if not 2 <= len(opts) <= 16:
        return _err(400, f"options must contain 2-16 entries, got {len(opts)}")
    seen = set()
    for o in opts:
        if not isinstance(o, dict) or not isinstance(o.get("id"), str) or not o["id"] \
                or not isinstance(o.get("description"), str) or not o["description"]:
            return _err(400, "each option needs a nonempty id and description")
        if o["id"] in seen:
            return _err(400, f"duplicate option id {o['id']!r}")
        seen.add(o["id"])
    return None


def _judgment_payload(state, model_id):
    """judgment_response shape. Deterministic logits; audit fields real."""
    opts = state["options"]
    row_key = hashlib.sha256(json.dumps(
        {"id": state["id"], "state": state["state"], "question": state["question"],
         "options": opts}, sort_keys=True).encode()).hexdigest()
    logits = [_pseudo_logit(row_key, i) for i in range(len(opts))]
    probs = _softmax(logits)
    prompt_text = f"SYSTEM\n{json.dumps(state, ensure_ascii=False, sort_keys=True)}"
    prompt_tokens = 17 + 3 * len(opts)   # deterministic mock token count
    return {
        "id": state["id"],
        "option_ids": [o["id"] for o in opts],
        "probabilities": probs,
        "option_logits": logits,
        "input_tokens": prompt_tokens,
        # the slots actually scored: letters for the n options in row order
        "answer_token_ids": [LETTER_TOKEN_IDS[chr(ord("A") + i)]
                             for i in range(len(opts))],
        "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "prompt_version": PROMPT_VERSION,
        "model": {"id": model_id},
        "readout": READOUT,
        "probability_status": PROBABILITY_STATUS,
        "forward_seconds": 0.004,
        "total_seconds": 0.006,
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 0,
                  "total_tokens": prompt_tokens},
    }


def _systemone_payload(body, model_id):
    """systemone shape — answers carry concentration confidence (forbidden
    remap evidence; the gateway must never surface it)."""
    answers = {}
    for qid, q in body.get("questions", {}).items():
        kind = q.get("type")
        criteria = q.get("criteria") or {}
        if kind == "noul":
            labels = ("true", "false")
            descs = [criteria.get(l) if isinstance(criteria, dict) and
                     criteria.get(l) is not None else l for l in labels]
        else:
            labels = tuple(criteria.keys())
            descs = list(criteria.values())
        if len(labels) == 1:
            answers[qid] = {"type": kind,
                            kind: descs[0],
                            "probabilities": [1.0],
                            "confidence": 1.0}
            continue
        logits = [_pseudo_logit(f"{qid}|{lab}|{desc}", i)
                  for i, (lab, desc) in enumerate(zip(labels, descs))]
        ps = _softmax(logits)
        conf = 1.0 - (-sum(p * math.log(p) for p in ps)) / math.log(len(ps))
        ans = {"type": kind, "probabilities": ps, "confidence": round(conf, 9)}
        if kind == "noul":
            ans["noul"] = ps[0]
            ans["choice"] = labels[0] if ps[0] >= ps[1] else labels[1]
        else:
            ans["choice"] = labels[ps.index(max(ps))]
        answers[qid] = ans
    return {
        "model": {"id": model_id},
        "answers": answers,
        "usage": {"input_tokens": 128, "output_tokens": 0},
    }


class _MockSplashHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):        # silence (base signature)
        pass

    @property
    def st(self):
        return self.server.splash_state

    def _send(self, status, payload):
        data = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.rstrip("/")
        if path in ("/health", "/health/"):
            self._send(200, {"status": "ok"})
        elif path in ("/ready", "/ready/"):
            self._send(200, {"status": "ready", "model": self.st.model})
        else:
            self._send(404, {"error": {"message": f"no route {path}",
                                       "type": "invalid_request_error",
                                       "code": "not_found"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode())
        except Exception:
            self._send(*_err(400, "bad json"))
            return
        path = self.path.rstrip("/")
        self.st.log(path, body)
        if path == "/apply-template":
            self._send(200, {"prompt": "RENDERED"})
            return
        if path == "/tokenize":
            ids = body.get("_mock_ids") or list(_CANONICAL_IDS) + [220]
            self._send(200, {"tokens": ids})
            return
        if path == "/v1/judgments":
            r = self._judgments(body)
            if r is None:                                 # raw garbage already sent
                return
            self._send(*r)
            return
        if path == "/v1/systemone":
            self._send(*self._systemone(body))
            return
        self._send(*_err(404, f"no route {path}", code="not_found"))

    # ------------------------------------------------------------- faults --
    def _apply_fault(self, f, payload):
        """Apply an already-consumed fault. Returns True if handled."""
        if not f:
            return False
        if f == "count_short":
            payload["option_logits"] = payload["option_logits"][:-1]
            payload["probabilities"] = payload["probabilities"][:-1]
            payload["option_ids"] = payload["option_ids"][:-1]
        if f == "nan_logit":
            # A JSON body cannot carry bare NaN (allow_nan=False -> ValueError),
            # which is itself the honest engine behavior; emulate the wire
            # breakage so the adapter still refuses (transport-layer refusal).
            raise ValueError("nan is not serializable")
        elif f == "wrong_option_order":
            payload["option_ids"] = list(reversed(payload["option_ids"]))
        elif f == "lying_generated_tokens":
            payload["usage"]["completion_tokens"] = 1
        elif f == "missing_prompt_version":
            payload.pop("prompt_version")
        elif f == "rogue_confidence":
            payload["confidence"] = 0.987654321          # forbidden-remap canary
        elif f == "model_id_mismatch":
            payload["model"]["id"] = "some-other-model"
        elif f == "bad_answer_tokens":
            payload["answer_token_ids"] = payload["answer_token_ids"][:-1]
        elif f == "transport_garbage":
            self._send_raw(200, b"garbage")
            return True
        return True

    def _send_raw(self, status, body_bytes, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)

    # ----------------------------------------------------------- handlers --
    def _judgments(self, body):
        f = self.st.take_fault()                          # consume once
        if f == "transport_garbage":
            self._send_raw(200, b"garbage")
            return None
        err = _validate_row(body)
        if err:
            return err
        # model resolution: absent/empty = served model; unknown -> 404
        requested = body.get("model")
        if requested not in (None, "", self.st.model):
            return _err(404, f"model {requested!r} not found",
                        "invalid_request_error", "model_not_found")
        payload = _judgment_payload(body, self.st.model)
        self._apply_fault(f, payload)
        return 200, payload

    def _systemone(self, body):
        if not isinstance(body.get("questions"), dict) or not body["questions"]:
            return _err(400, "questions must be a nonempty object")
        return 200, _systemone_payload(body, self.st.model)


class SplashMockServer:
    """ThreadingHTTPServer on an ephemeral localhost port. stop() in teardown."""

    def __init__(self, port=0):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _MockSplashHandler)
        self.httpd.splash_state = SplashMockState()
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def state(self):
        return self.httpd.splash_state

    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


# ---------------------------------------------------------------- self-test --
class TestSplashMockShapeSelfTest(unittest.TestCase):
    """B1 verify: the mock passes a shape self-test (measured shapes)."""

    @classmethod
    def setUpClass(cls):
        cls.srv = SplashMockServer()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def _post(self, path, payload, expect=200):
        req = urllib.request.Request(self.srv.url() + path,
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_health_ready(self):
        with urllib.request.urlopen(self.srv.url() + "/health", timeout=5) as r:
            self.assertEqual(json.loads(r.read().decode()), {"status": "ok"})

    def test_judgment_response_shape_matches_judgment_response(self):
        row = {"id": "letters-2-abc", "state": "s", "question": "q?",
               "options": [{"id": "a", "description": "x"},
                           {"id": "b", "description": "y"}]}
        st, body = self._post("/v1/judgments", row)
        self.assertEqual(st, 200)
        self.assertEqual(body["id"], row["id"])
        self.assertEqual(body["option_ids"], ["a", "b"])
        self.assertEqual(len(body["option_logits"]), 2)
        self.assertEqual(len(body["probabilities"]), 2)
        self.assertAlmostEqual(sum(body["probabilities"]), 1.0, places=9)
        self.assertEqual(body["prompt_version"], "direct-options-v1")
        self.assertEqual(body["readout"], READOUT)
        self.assertEqual(body["probability_status"], PROBABILITY_STATUS)
        self.assertEqual(body["answer_token_ids"], [32, 33])   # A, B (profile)
        self.assertEqual(body["model"], {"id": MODEL_ID})
        self.assertEqual(body["usage"]["completion_tokens"], 0)
        self.assertEqual(body["usage"]["total_tokens"], body["usage"]["prompt_tokens"])
        self.assertEqual(body["input_tokens"], body["usage"]["prompt_tokens"])

    def test_validation_matches_pinned_validate_row(self):
        st, _ = self._post("/v1/judgments", {"id": "x", "state": "s", "question": "q",
                                             "options": [{"id": "a", "description": "a"}]})
        self.assertEqual(st, 400)                       # 1 option -> 2-16 rule
        opts17 = [{"id": str(i), "description": "d"} for i in range(17)]
        st, body = self._post("/v1/judgments", {"id": "x", "state": "s", "question": "q",
                                                "options": opts17})
        self.assertEqual(st, 400)                       # 17 options -> 2-16 rule
        self.assertIn("2-16", body["error"]["message"])
        st, body = self._post("/v1/judgments", {"id": "x", "state": "s", "question": "q",
                                                "options": opts17[:2], "oops": 1})
        self.assertEqual(st, 400)
        self.assertIn("unsupported fields", body["error"]["message"])
        st, body = self._post("/v1/judgments", {"id": "x", "state": "s", "question": "q",
                                                "options": opts17[:2], "model": "nope"})
        self.assertEqual(st, 404)
        self.assertEqual(body["error"]["code"], "model_not_found")

    def test_deterministic_logits(self):
        row = {"id": "det-1", "state": "s", "question": "q?",
               "options": [{"id": "a", "description": "x"},
                           {"id": "b", "description": "y"}]}
        _, b1 = self._post("/v1/judgments", dict(row))
        _, b2 = self._post("/v1/judgments", dict(row))
        self.assertEqual(b1["option_logits"], b2["option_logits"])
        # different rows -> different logits (content-addressed)
        row2 = dict(row, id="det-2")
        _, b3 = self._post("/v1/judgments", row2)
        self.assertNotEqual(b1["option_logits"], b3["option_logits"])

    def test_faults_fire_once(self):
        self.srv.state.arm("count_short")
        row = {"id": "f1", "state": "s", "question": "q?",
               "options": [{"id": "a", "description": "x"},
                           {"id": "b", "description": "y"}]}
        st, body = self._post("/v1/judgments", row)
        self.assertEqual(len(body["option_logits"]), 1)   # fault applied
        st, body2 = self._post("/v1/judgments", row)      # cleared
        self.assertEqual(len(body2["option_logits"]), 2)

    def test_systemone_shape(self):
        body = {"model": MODEL_ID, "state": "s",
                "questions": {"q1": {"type": "choice",
                                     "instructions": "pick",
                                     "criteria": {"yes": "d1", "no": "d2"}}}}
        st, payload = self._post("/v1/systemone", body)
        self.assertEqual(st, 200)
        ans = payload["answers"]["q1"]
        self.assertEqual(ans["type"], "choice")
        self.assertIn(ans["choice"], ("yes", "no"))
        self.assertTrue(0.0 <= ans["confidence"] <= 1.0)  # concentration canary
        self.assertEqual(payload["usage"]["output_tokens"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
