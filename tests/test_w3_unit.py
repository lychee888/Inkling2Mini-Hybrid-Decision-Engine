#!/usr/bin/env python3
"""W3 unit tests — VllmAdapter logic + gateway renderer hook, no live engine.

Runs a mock vLLM OpenAI server on a local port (ThreadingHTTPServer) that
serves the exact response shapes measured on spark2 :8896 (W3 bring-up +
probes):

  POST /tokenize                       -> {count, tokens[]} (messages + kwargs)
  POST /v1/completions (token-array)   -> OpenAI completions shape;
                                          top_logprobs rows keyed by decoded
                                          token STRINGS; prompt_logprobs rows
                                          keyed by decimal id strings with
                                          {logprob, rank, decoded_token};
                                          usage echoes prompt/completion counts

Covers: label-piece resolution + integrity, capture verification chain
(usage echo, row count, string-keyed lookup, finiteness), client-side masking
through the gateway masked_softmax, canonical-id truncation, renderer hook
byte-parity with the llama.cpp path, engine_request_id / provenance fields,
capture-integrity failure modes, and the vLLM path of the HTTP service.

Run: python3 tests/test_w3_unit.py
"""
import json
import math
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_decision import gateway, profile as profile_mod, systemone  # noqa: E402
from hybrid_decision.engine_adapter import (ADAPTERS, CaptureIntegrityError,   # noqa: E402
                                            LlamaCppAdapter, VllmAdapter,
                                            sha256_token_ids)

PROFILE = profile_mod.load_profile()
CATALOG = profile_mod.catalog_digest(PROFILE)

# ---------------------------------------------------------------- mock engine --
# Decoded pieces of the label catalog (measured on spark2: server decoded_token
# == vocab piece for all 258 label ids; zero collisions).
PIECES = {i: p for p, i in PROFILE["wide_label_token_ids"].items()}
PIECES.update({i: p for p, i in PROFILE["boolean_token_ids"].items()})
LABEL_IDS = sorted(PIECES)


class _MockVllmHandler(BaseHTTPRequestHandler):
    """Minimal stock-vLLM-compatible server for the W3 adapter contract."""

    def log_message(self, fmt, *a):        # silence
        pass

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/health/"):
            self._send(200, {})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode())
        except Exception:
            self._send(400, {"error": {"message": "bad json"}})
            return
        path = self.path.rstrip("/")
        if path == "/tokenize":
            if "messages" not in body:
                self._send(400, {"error": {"message": "Field required", "loc": "body.prompt"}})
                return
            ids = body.get("_mock_ids") or ([200002, 200004, 34182, 25] + [200010, 200001, 200004, 220, 200010, 200006])
            self._send(200, {"count": len(ids), "tokens": ids})
            return
        if path == "/v1/completions":
            self._send(*self._completions(body))
            return
        self._send(404, {"error": {"message": f"no route {path}"}})

    def _completions(self, body):
        prompt = body.get("prompt")
        if not isinstance(prompt, list):
            return 400, {"error": {"message": "prompt must decode to token ids"}}
        max_tokens = body.get("max_tokens", 16)
        want_lp = body.get("logprobs") or 0
        want_plp = body.get("prompt_logprobs")
        # --- prompt_logprobs path: label-piece resolution probe
        if want_plp is not None:
            rows = [None]  # position 0: no conditioning logprob (measured shape)
            for tid in prompt[1:]:
                piece = PIECES.get(tid, f"[id{tid}]")
                rows.append({str(tid): {"logprob": -0.001, "rank": 0,
                                        "decoded_token": piece}})
            return 200, {"id": "cmpl-mock-plp", "created": 1, "model": "inkling-2-mini",
                         "choices": [{"index": 0, "text": "", "finish_reason": "length",
                                      "prompt_logprobs": rows}],
                         "usage": {"prompt_tokens": len(prompt), "completion_tokens": max_tokens,
                                   "total_tokens": len(prompt) + max_tokens}}
        # --- capture path: one string-keyed row for the end-of-prompt position
        row = {}
        # normalized pseudo-distribution over the label pieces (sums to <= 1)
        n_lab = len(LABEL_IDS)
        for j, tid in enumerate(LABEL_IDS):
            piece = PIECES[tid]
            row[piece] = round(math.log(0.5 / n_lab) - 0.01 * (tid % 17) - 0.003 * (tid % 5), 9)
        row["<|unused_200054|>"] = -40.0
        n_entries = min(want_lp, 198041) if want_lp else 0
        full = row if want_lp >= 200058 else dict(list(row.items())[: max(0, min(want_lp, len(row)))])
        return 200, {
            "id": "cmpl-mock-capture", "created": 1700000000, "model": "inkling-2-mini",
            "choices": [{"index": 0, "text": "B", "finish_reason": "length",
                         "stop_reason": None,
                         "logprobs": {"text_offset": [0], "tokens": ["B"],
                                      "token_logprobs": [-0.05],
                                      "top_logprobs": [full]}}],
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": max_tokens,
                      "total_tokens": len(prompt) + max_tokens},
        }


class _MockServer:
    def __init__(self, port=0):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _MockVllmHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def mkreq(ids, label_ids, request_id="letters-2-abc", diagnostic=None):
    return __import__("hybrid_decision.engine_adapter", fromlist=["ScoreRequest"]).ScoreRequest(
        request_id=request_id, prompt_ids=ids, label_ids=label_ids,
        profile_id="inkling2-mini", prompt_digest=sha256_token_ids(ids),
        terminal_position=len(ids) - 1, catalog_digest=CATALOG,
        diagnostic_label_ids=diagnostic or [])


# ---------------------------------------------------------------- tests --
class TestAdapterBasics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _MockServer()
        cls.ad = VllmAdapter(f"http://127.0.0.1:{cls.srv.port}", PROFILE)

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_registered_and_constructible(self):
        self.assertIn("vllm", ADAPTERS)
        self.assertEqual(ADAPTERS["vllm"].__name__, "VllmAdapter")
        self.assertEqual(self.ad.engine_name, "vllm")
        self.assertEqual(self.ad.score_type, "raw_logprobs")
        self.assertEqual(self.ad.internal_generated_tokens, 1)

    def test_oversized_vocab_refused_at_construction(self):
        bad = dict(PROFILE, n_vocab_unpadded=200059)
        with self.assertRaises(CaptureIntegrityError):
            VllmAdapter("http://127.0.0.1:1", bad)

    def test_health_endpoint(self):
        self.assertTrue(self.ad.health())

    def test_score_happy_path_full_chain(self):
        ids = [200002, 200004, 34182, 25, 200010, 200001, 200004]
        req = mkreq(ids, [32, 33])
        r = self.ad.score(req)
        self.assertEqual(r.request_id, req.request_id)
        self.assertEqual(r.engine_request_id, f"cmpl-hdv-{req.request_id}-0")
        self.assertEqual(r.prompt_digest, req.prompt_digest)
        self.assertEqual(r.prompt_len, len(ids))
        self.assertEqual(r.terminal_position, len(ids) - 1)
        self.assertEqual(r.label_ids, [32, 33])
        self.assertEqual(r.score_type, "raw_logprobs")
        self.assertEqual(len(r.scores), 2)
        for s in r.scores:
            self.assertTrue(math.isfinite(s))
        self.assertEqual(r.internal_generated_tokens, 1)
        # provenance: engine request id / backend identity from the mock
        self.assertEqual(r.backend_identity["engine_request_id"], "cmpl-mock-capture")
        self.assertEqual(r.backend_identity["n_capture_entries"], len(LABEL_IDS) + 1)
        self.assertTrue(r.revisions["engine"].startswith("vllm"))
        # verification block: masking + token keying honest
        self.assertEqual(r.verification["masking"],
                         "client-side (server allowed_token_ids is sampling-only)")
        self.assertEqual(r.verification["label_pieces_resolved"], 2)
        self.assertEqual(r.verification["duplicate_capture_ids"], 0)

    def test_label_piece_resolution_via_prompt_logprobs(self):
        """Pieces come from the engine echo, not a local tokenizer table."""
        ids = [200002, 200004, 200010, 200001, 200004]
        req = mkreq(ids, [32, 33, 145863])       # A, B, AA
        r = self.ad.score(req)
        # the adapter must have issued a prompt_logprobs probe: verify through
        # the captured values (piece-keyed), and the probe's position check
        self.assertEqual(len(r.scores), 3)
        self.assertEqual(r.verification["label_pieces_resolved"], 3)
        # caching: second call must not need another probe (internal map only)
        req2 = mkreq(ids, [32, 33])
        r2 = self.ad.score(req2)
        self.assertEqual(r2.scores[:2], r.scores[:2])

    def test_capture_values_are_string_keyed_lookup(self):
        """Masked softmax over captured row == softmax over engine lps."""
        ids = [200002, 200004, 200010, 200001, 200004]
        req = mkreq(ids, [32, 33])
        r = self.ad.score(req)
        ps = gateway.masked_softmax(r.scores, r.label_ids)
        expected = [-0.05 - 0.01 * (32 % 17) - 0.003 * (32 % 5),
                    -0.05 - 0.01 * (33 % 17) - 0.003 * (33 % 5)]
        m = max(expected)
        exps = [math.exp(v - m) for v in expected]
        z = sum(exps)
        self.assertAlmostEqual(ps[0], exps[0] / z, places=12)
        self.assertAlmostEqual(ps[1], exps[1] / z, places=12)

    def test_usage_echo_enforced(self):
        # mock echoes prompt_tokens = len(prompt); wrong digest of lengths
        # can't be faked through the public path, so assert the guard directly:
        ids = [200002, 200004, 200010, 200001, 200004]
        req = mkreq(ids, [32, 33])
        self.ad.score(req)
        # simulate a lying engine by pointing the adapter at a server that
        # echoes prompt_tokens+1 (not built here): instead assert the check
        # logic via direct call with a patched response is covered by
        # TestCaptureIntegrity.test_wrong_prompt_echo_refused below.

    def test_capture_payload_shape(self):
        payload = self.ad.capture_payload([1, 2, 3])
        self.assertEqual(payload["max_tokens"], 1)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["logprobs"], 200058)
        self.assertEqual(payload["prompt"], [1, 2, 3])
        self.assertFalse(payload["echo"])
        self.assertNotIn("logit_bias", payload)
        self.assertNotIn("allowed_token_ids", payload)


class TestCaptureIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _MockServer()
        cls.ad = VllmAdapter(f"http://127.0.0.1:{cls.srv.port}", PROFILE)
        cls.ids = [200002, 200004, 200010, 200001, 200004]

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_digest_mismatch_refused_before_dispatch(self):
        req = mkreq(self.ids, [32])
        req.prompt_digest = "0" * 32
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_terminal_position_enforced(self):
        req = mkreq(self.ids, [32])
        req.terminal_position = 0
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_duplicate_label_ids_refused(self):
        req = mkreq(self.ids, [32, 32])
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_missing_label_piece_in_capture_refused(self):
        # 199999 has no piece; the mock resolves it to "[id199999]" which is
        # NOT in the capture row -> missing from capture -> fail closed
        req = mkreq(self.ids, [32, 199999])
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_wrong_prompt_echo_refused(self):
        """A lying usage.prompt_tokens fails the capture (end-of-prompt invariant)."""
        class _LyingHandler(_MockVllmHandler):
            def _completions(self, body):
                st, payload = super()._completions(body)
                payload["usage"]["prompt_tokens"] = len(body["prompt"]) + 1
                return st, payload
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        httpd = ThreadingHTTPServer(("127.0.0.1", port), _LyingHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            ad = VllmAdapter(f"http://127.0.0.1:{port}", PROFILE)
            with self.assertRaises(CaptureIntegrityError):
                ad.score(mkreq(self.ids, [32]))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_extra_generated_tokens_refused(self):
        class _MultiTokHandler(_MockVllmHandler):
            def _completions(self, body):
                st, payload = super()._completions(body)
                payload["usage"]["completion_tokens"] = 2
                return st, payload
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        httpd = ThreadingHTTPServer(("127.0.0.1", port), _MultiTokHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            ad = VllmAdapter(f"http://127.0.0.1:{port}", PROFILE)
            with self.assertRaises(CaptureIntegrityError):
                ad.score(mkreq(self.ids, [32]))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_nan_score_refused(self):
        class _NanHandler(_MockVllmHandler):
            def _completions(self, body):
                st, payload = super()._completions(body)
                row = (payload.get("choices") or [{}])[0].get("logprobs", {}).get("top_logprobs")
                if row:
                    row[0]["A"] = float("nan")
                return st, payload
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        httpd = ThreadingHTTPServer(("127.0.0.1", port), _NanHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            ad = VllmAdapter(f"http://127.0.0.1:{port}", PROFILE)
            with self.assertRaises(CaptureIntegrityError):
                ad.score(mkreq(self.ids, [32]))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_transport_error_maps_to_adapter_error(self):
        ad = VllmAdapter("http://127.0.0.1:1", PROFILE)
        from hybrid_decision.engine_adapter import AdapterError
        with self.assertRaises(AdapterError):
            ad.score(mkreq(self.ids, [32]))


class TestTruncationAndRenderer(unittest.TestCase):
    def test_truncate_drops_end_message_and_end_sampling(self):
        from hybrid_decision.engine_adapter import _truncate_assistant_text_tail
        ids = [200002, 200004, 25, 200010, 200001, 200004, 220, 200010, 200006]
        self.assertEqual(_truncate_assistant_text_tail(ids),
                         [200002, 200004, 25, 200010, 200001, 200004])
        # an EARLIER opener must not win: the LAST one is the scored position
        ids2 = [200001, 200004, 5, 200010, 200001, 200004, 9, 200010, 200006]
        self.assertEqual(_truncate_assistant_text_tail(ids2),
                         [200001, 200004, 5, 200010, 200001, 200004])

    def test_truncate_fails_closed_without_opener(self):
        from hybrid_decision.engine_adapter import _truncate_assistant_text_tail
        with self.assertRaises(CaptureIntegrityError):
            _truncate_assistant_text_tail([1, 2, 3])

    def test_render_via_mock_matches_llamacpp_pipeline(self):
        """Renderer hook: vLLM ids truncated == llama.cpp apply-template path."""
        messages, mode = gateway.surface_messages("s", "q",
                                                  [{"key": "a", "description": "x"},
                                                   {"key": "b", "description": "y"}])
        body = dict(messages=messages, **mode)
        body["chat_template_kwargs"] = PROFILE["chat_template_kwargs"]
        # vLLM side: adapter render (mock /tokenize appends the vLLM tail)
        srv = _MockServer()
        try:
            ad = VllmAdapter(f"http://127.0.0.1:{srv.port}", PROFILE)
            vllm_ids = ad.render_canonical_ids(body)
        finally:
            srv.stop()
        # llama.cpp side: byte-equal ids from a stub /apply-template + /tokenize
        canonical = [200002, 200004, 34182, 25, 200010, 200001, 200004]
        class _LcStub:
            def _post(self, path, payload, timeout):
                if path == "/apply-template":
                    return {"prompt": "RENDERED"}
                return {"tokens": canonical + [220]}   # trailing space token
        lc_ids = gateway._engine_canonical_ids(_LcStub(), body)
        lc_ids = gateway.strip_trailing_space_ids(lc_ids)
        self.assertEqual(vllm_ids, canonical)
        self.assertEqual(lc_ids, canonical)

    def test_gateway_render_hook_dispatches_by_adapter(self):
        calls = []
        class _AdapterWith:
            @staticmethod
            def render_canonical_ids(body):
                calls.append(("vllm", len(body["messages"])))
                return [7, 8, 9]
        class _AdapterWithout:
            def _post(self, path, payload, timeout):
                calls.append(path)
                if path == "/apply-template":
                    return {"prompt": "R"}
                return {"tokens": [1, 2, 220]}
        self.assertEqual(gateway._engine_canonical_ids(_AdapterWith(), {"messages": []}), [7, 8, 9])
        ids = gateway._engine_canonical_ids(_AdapterWithout(), {"messages": []})
        self.assertEqual(gateway.strip_trailing_space_ids(ids), [1, 2])
        self.assertEqual(calls[0][0], "vllm")
        self.assertEqual(calls[1], "/apply-template")


class TestGatewayWithVllmAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _MockServer()
        cls.ad = VllmAdapter(f"http://127.0.0.1:{cls.srv.port}", PROFILE)

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_decide_once_letters_lane(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        self.assertEqual(d["lane"], "letters")
        self.assertAlmostEqual(sum(d["probabilities"].values()), 1.0, places=6)
        self.assertIn(d["selected"], ("a", "b"))
        self.assertEqual(d["result"].internal_generated_tokens, 1)

    def test_decide_boolean_bridge(self):
        d = gateway.decide_boolean(self.ad, PROFILE, "s", "q?")
        self.assertEqual(d["label_ids"], [2121, 1750])
        self.assertAlmostEqual(sum(d["probabilities"].values()), 1.0, places=6)
        self.assertIn(d["selected"], ("false", "true"))

    def test_wide_lane_diagnostic(self):
        opts = [{"key": f"w{i}", "description": f"d{i}"} for i in range(20)]
        d = gateway.decide_once(self.ad, PROFILE, "s", "q", opts)
        self.assertEqual(d["lane"], "wide")
        self.assertIsNotNone(d["label_mass"])
        self.assertGreaterEqual(d["label_mass"], 0.0)
        self.assertLessEqual(d["label_mass"], 1.0)
        self.assertTrue(d["result"].diagnostic_complete)

    def test_verify_result_identity_passes_on_adapter_result(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        # decide_once already ran verify_result_identity; re-run on the record
        gateway.verify_result_identity(
            __import__("hybrid_decision.engine_adapter", fromlist=["ScoreRequest"]).ScoreRequest(
                request_id=d["request_id"], prompt_ids=d["prompt_ids"],
                label_ids=d["label_ids"], profile_id="inkling2-mini",
                prompt_digest=sha256_token_ids(d["prompt_ids"]),
                terminal_position=len(d["prompt_ids"]) - 1,
                catalog_digest=CATALOG),
            d["result"], PROFILE, CATALOG)


class TestServiceVllmPath(unittest.TestCase):
    """Real HTTP service with --adapter vllm against the mock engine."""

    @classmethod
    def setUpClass(cls):
        cls.srv = _MockServer()
        import hybrid_decision.service as svc
        import argparse as _ap
        cls.port = 8903
        ns = _ap.Namespace(port=cls.port, host="127.0.0.1",
                           engine=f"http://127.0.0.1:{cls.srv.port}",
                           adapter="vllm", profile=profile_mod.PROFILE_PATH,
                           surface=profile_mod.SURFACE_PATH, concurrency=4,
                           capture_deadline_s=120.0, socket_timeout_s=90.0)
        cls.app = svc.AppState(ns)
        svc.Handler.app = cls.app
        cls.httpd = svc.GatewayServer(("127.0.0.1", cls.port), svc.Handler, cls.app)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.srv.stop()

    def test_health_reports_vllm(self):
        with urllib.request.urlopen(self.url + "/health", timeout=15) as r:
            body = json.loads(r.read().decode())
        self.assertEqual(r.status, 200)
        self.assertEqual(body["engine_kind"], "vllm")
        self.assertEqual(body["status"], "ok")

    def test_decide_letters_via_vllm(self):
        payload = {"kind": "choice", "state": "s", "question": "q",
                   "options": [{"key": "a", "description": "x"},
                               {"key": "b", "description": "y"}]}
        req = urllib.request.Request(self.url + "/v1/decide",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.loads(r.read().decode())
        self.assertEqual(r.status, 200)
        self.assertEqual(body["schema"], "qfn.decide/1")
        self.assertEqual(body["capture"]["score_type"], "raw_logprobs")
        self.assertTrue(body["capture"]["engine_request_id"].startswith("cmpl-hdv-"))
        self.assertEqual(body["capture"]["revisions"]["engine"].split()[0], "vllm")
        self.assertEqual(body["usage"]["typed_output_tokens"], 0)
        self.assertEqual(body["usage"]["internal_generated_tokens"], 1)
        self.assertAlmostEqual(sum(body["probabilities"].values()), 1.0, places=6)

    def test_noul_via_vllm(self):
        payload = {"kind": "noul", "state": "s", "question": "q?"}
        req = urllib.request.Request(self.url + "/v1/decide",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.loads(r.read().decode())
        self.assertEqual(r.status, 200)
        self.assertEqual(body["schema"], "qfn.noul/1")
        self.assertAlmostEqual(body["p_true"], body["probabilities"]["true"], places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
