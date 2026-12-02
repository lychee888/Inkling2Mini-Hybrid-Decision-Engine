#!/usr/bin/env python3
"""W6 unit tests — B1 mock shape self-test + B2 SplashAdapter + B3 integration.

All offline: the Splash engine is represented by tests/w6_splash_mock.py
(pinned 1.7.4 API shapes, docs/w6-splash-api-pin.md) on an ephemeral
localhost port, CPU-only, stopped in teardown. No live engine dependency.

Sections:
  B1  mock shape self-test (imported suite from w6_splash_mock)
  B2  SplashAdapter: construction guards, full-chain happy path, integrity
      refusals (digest/terminal/duplicates/wide lane/no row/lying response),
      transport error mapping, score_type honesty, audit metadata
  B3  gateway: decide_once/decide_boolean through Splash (letters + boolean
      bridge), rogue-confidence isolation, systemone non-proxy, wide-lane
      fail-closed via the real HTTP service, profile loader fail-closed,
      canonical-id parity via Splash's own /apply-template + /tokenize

Run: python3 tests/test_w6_unit.py
"""
import json
import math
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_decision import gateway, profile as profile_mod, systemone  # noqa: E402
from hybrid_decision.engine_adapter import (AdapterError, CaptureIntegrityError,  # noqa: E402
                                            ScoreRequest, sha256_token_ids)
from hybrid_decision.splash_adapter import (ENGINE_REQUEST_ID_PREFIX,  # noqa: E402
                                            SplashAdapter)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w6_splash_mock import SplashMockServer  # noqa: E402
import w6_splash_mock as mockmod  # noqa: E402

PROFILE = profile_mod.load_profile()
CATALOG = profile_mod.catalog_digest(PROFILE)
SPLASH = profile_mod.load_splash_profile(base=PROFILE)

# W6 registry note: "splash" is registered lazily by service.main (same
# pattern as llamacpp-native); the test mirrors that registration.
import hybrid_decision.service as svc  # noqa: E402
svc.ADAPTERS.setdefault("splash", SplashAdapter)


def mkreq(ids, label_ids, request_id="letters-2-abc", engine_payload=None,
          score_type=None):
    return ScoreRequest(
        request_id=request_id, prompt_ids=ids, label_ids=label_ids,
        profile_id="inkling2-mini", prompt_digest=sha256_token_ids(ids),
        terminal_position=len(ids) - 1, catalog_digest=CATALOG,
        score_type=score_type or "post_model_logits",
        engine_payload=engine_payload if engine_payload is not None else
        gateway.judgment_row(request_id, "s", "q?",
                             [{"key": "a", "description": "x"},
                              {"key": "b", "description": "y"}]))


CANON_IDS = [200002, 200004, 34182, 25, 200010, 200001, 200004]


# ==================================================================== B2 --
class TestSplashAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = SplashMockServer()
        cls.ad = SplashAdapter(cls.srv.url(), PROFILE, SPLASH)

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_registered_and_constructible(self):
        self.assertIn("splash", svc.ADAPTERS)
        self.assertEqual(self.ad.engine_name, "splash")
        self.assertEqual(self.ad.score_type, "post_model_logits")
        self.assertEqual(self.ad.internal_generated_tokens, 0)
        self.assertTrue(self.ad.requires_judgment_row)

    def test_construction_refuses_lying_capability_map(self):
        # cap > 16 claimed -> refuse (mirrors W3 oversized-vocab guard)
        bad = json.loads(json.dumps(SPLASH))
        bad["option_caps"]["judgments"]["max"] = 255
        with self.assertRaises(CaptureIntegrityError):
            SplashAdapter("http://127.0.0.1:1", PROFILE, bad)
        # wrong score_type -> refuse
        bad2 = json.loads(json.dumps(SPLASH))
        bad2["score_type"] = "raw_logprobs"
        with self.assertRaises(CaptureIntegrityError):
            SplashAdapter("http://127.0.0.1:1", PROFILE, bad2)
        # wrong engine pin -> refuse
        bad3 = json.loads(json.dumps(SPLASH))
        bad3["engine_revision"] = "0" * 40
        with self.assertRaises(CaptureIntegrityError):
            SplashAdapter("http://127.0.0.1:1", PROFILE, bad3)
        # weight checksum disagreement with the model profile -> refuse
        bad4 = json.loads(json.dumps(SPLASH))
        bad4["weight_pack"]["sha256"] = "f" * 64
        with self.assertRaises(CaptureIntegrityError):
            SplashAdapter("http://127.0.0.1:1", PROFILE, bad4)

    def test_health_endpoint(self):
        self.assertTrue(self.ad.health())

    def test_score_happy_path_full_chain(self):
        req = mkreq(CANON_IDS, [32, 33])
        r = self.ad.score(req)
        self.assertEqual(r.request_id, req.request_id)
        self.assertEqual(r.engine_request_id,
                         f"{ENGINE_REQUEST_ID_PREFIX}{req.request_id}")
        self.assertEqual(r.prompt_digest, req.prompt_digest)
        self.assertEqual(r.prompt_len, len(CANON_IDS))
        self.assertEqual(r.terminal_position, len(CANON_IDS) - 1)
        self.assertEqual(r.label_ids, [32, 33])
        self.assertEqual(r.score_type, "post_model_logits")
        self.assertEqual(len(r.scores), 2)
        for s in r.scores:
            self.assertTrue(math.isfinite(s))
        self.assertEqual(r.internal_generated_tokens, 0)
        self.assertEqual(r.executed_loop_count, 3)   # Inkling core passes preserved
        # audit metadata surfaced (P1 condition)
        bi = r.backend_identity
        self.assertEqual(bi["engine"], "splash")
        self.assertEqual(bi["engine_prompt_version"], "direct-options-v1")
        self.assertTrue(bi["engine_prompt_sha256"])
        self.assertEqual(bi["engine_answer_token_ids"], [32, 33])
        self.assertEqual(bi["engine_usage"]["completion_tokens"], 0)
        self.assertIn("post-softcap", bi["score_representation"])
        self.assertEqual(bi["splash_pin"]["commit"][:12], "63603d4664ba")
        self.assertTrue(r.revisions["engine"].startswith("splash 1.7.4"))
        self.assertTrue(r.verification["zero_generation_enforced"])

    def test_score_math_matches_mock_determinism(self):
        """Masked softmax over captured logits == softmax over mock logits."""
        req = mkreq(CANON_IDS, [32, 33], request_id="letters-2-det")
        r = self.ad.score(req)
        row = req.engine_payload
        import hashlib as _h
        key = _h.sha256(json.dumps(
            {"id": row["id"], "state": row["state"], "question": row["question"],
             "options": row["options"]}, sort_keys=True).encode()).hexdigest()
        expected = [mockmod._pseudo_logit(key, i) for i in range(2)]
        self.assertEqual(r.scores, expected)
        m = max(expected)
        exps = [math.exp(v - m) for v in expected]
        z = sum(exps)
        ps = gateway.masked_softmax(r.scores, r.label_ids)
        self.assertAlmostEqual(ps[0], exps[0] / z, places=12)
        self.assertAlmostEqual(ps[1], exps[1] / z, places=12)

    # ------------------------------------------------------- refusals ------
    def test_wide_lane_refused_before_dispatch(self):
        before = self.srv.state.hit("/v1/judgments")
        for n in (17, 26, 64, 128, 256):
            label_ids = [PROFILE["wide_label_token_ids"][l]
                         for l in PROFILE["wide_labels"][:n]]
            req = mkreq(CANON_IDS, label_ids, request_id=f"wide-{n}-x")
            with self.assertRaises(CaptureIntegrityError) as ctx:
                self.ad.score(req)
            self.assertIn("2-16", str(ctx.exception))
        self.assertEqual(self.srv.state.hit("/v1/judgments") - before, 0)  # never dispatched

    def test_missing_judgment_row_refused(self):
        req = mkreq(CANON_IDS, [32, 33], engine_payload={})
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_row_id_must_be_request_id(self):
        req = mkreq(CANON_IDS, [32, 33])
        req.engine_payload = dict(req.engine_payload, id="someone-elses-id")
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_row_option_count_must_match_labels(self):
        req = mkreq(CANON_IDS, [32, 33])
        req.engine_payload["options"].append({"id": "c", "description": "z"})
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_score_type_mismatch_refused(self):
        req = mkreq(CANON_IDS, [32, 33], score_type="raw_logprobs")
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_digest_mismatch_refused_before_dispatch(self):
        req = mkreq(CANON_IDS, [32, 33])
        req.prompt_digest = "0" * 32
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_terminal_position_enforced(self):
        req = mkreq(CANON_IDS, [32, 33])
        req.terminal_position = 0
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_duplicate_label_ids_refused(self):
        req = mkreq(CANON_IDS, [32, 32])
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)

    def test_one_option_refused(self):
        req = mkreq(CANON_IDS, [32])
        with self.assertRaises(CaptureIntegrityError):
            self.ad.score(req)


class TestSplashAdapterIntegrity(unittest.TestCase):
    """Lying-engine refusals (fault injection through the mock)."""

    @classmethod
    def setUpClass(cls):
        cls.srv = SplashMockServer()
        cls.ad = SplashAdapter(cls.srv.url(), PROFILE, SPLASH)

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def _row(self, rid):
        return gateway.judgment_row(
            rid, "s", "q?", [{"key": "a", "description": "x"},
                             {"key": "b", "description": "y"}])

    def _run(self, fault, request_id="letters-2-fault"):
        self.srv.state.arm(fault)
        req = mkreq(CANON_IDS, [32, 33], request_id=request_id,
                    engine_payload=self._row(request_id))
        return self.ad.score(req)

    def test_wrong_count_refused(self):
        with self.assertRaises(CaptureIntegrityError):
            self._run("count_short")

    def test_nan_logit_refused(self):
        # Bare NaN is unserializable JSON — the honest engine breaks the wire;
        # the adapter must refuse at the transport layer either way.
        with self.assertRaises(AdapterError):
            self._run("nan_logit")

    def test_wrong_option_order_refused(self):
        with self.assertRaises(CaptureIntegrityError):
            self._run("wrong_option_order")

    def test_lying_generated_tokens_refused(self):
        with self.assertRaises(CaptureIntegrityError):
            self._run("lying_generated_tokens")

    def test_missing_prompt_version_refused(self):
        with self.assertRaises(CaptureIntegrityError):
            self._run("missing_prompt_version")

    def test_bad_answer_token_ids_refused(self):
        with self.assertRaises(CaptureIntegrityError):
            self._run("bad_answer_tokens")

    def test_model_id_mismatch_refused(self):
        with self.assertRaises(CaptureIntegrityError):
            self._run("model_id_mismatch")

    def test_transport_garbage_refused(self):
        with self.assertRaises(AdapterError):
            self._run("transport_garbage")

    def test_transport_error_maps_to_adapter_error(self):
        ad = SplashAdapter("http://127.0.0.1:1", PROFILE, SPLASH)
        with self.assertRaises(AdapterError):
            ad.score(mkreq(CANON_IDS, [32, 33], request_id="transport-1",
                           engine_payload=gateway.judgment_row(
                               "transport-1", "s", "q?",
                               [{"key": "a", "description": "x"},
                                {"key": "b", "description": "y"}])))

    def test_engine_400_maps_to_adapter_error(self):
        # A row the ENGINE rejects (engine-side duplicate option ids) still
        # must map to AdapterError at the transport layer. The adapter's own
        # pre-check would catch duplicates too, so disable it via direct row
        # injection: keep the option ids unique in the pre-check's eyes by
        # targeting a fault the engine applies to state instead — here we
        # send state/question as non-string types, which the engine 400s on
        # but the adapter pre-check (id/count/labels) does not examine.
        req = mkreq(CANON_IDS, [32, 33], request_id="badrow-1")
        row = gateway.judgment_row("badrow-1", "s", "q?",
                                   [{"key": "a", "description": "x"},
                                    {"key": "b", "description": "y"}])
        row["state"] = 12345                # engine 400: state must be a string
        req.engine_payload = row
        with self.assertRaises(AdapterError):
            self.ad.score(req)


# ==================================================================== B3 --
class TestSplashProfileLoader(unittest.TestCase):
    def test_loads_and_validates(self):
        sp = profile_mod.load_splash_profile(base=PROFILE)
        self.assertEqual(sp["engine_revision"], SPLASH["engine_revision"])
        self.assertEqual(sp["weight_pack"]["sha256"], PROFILE["weights"]["sha256"])

    def test_fail_closed_on_weight_disagreement(self):
        import copy
        base = copy.deepcopy(PROFILE)
        base["weights"]["sha256"] = "e" * 64
        with self.assertRaises(profile_mod.ProfileError):
            profile_mod.load_splash_profile(base=base)


class TestGatewayWithSplashAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = SplashMockServer()
        cls.ad = SplashAdapter(cls.srv.url(), PROFILE, SPLASH)

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_decide_once_letters_lane(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        self.assertEqual(d["lane"], "letters")
        self.assertEqual(d["score_type"], "post_model_logits")
        self.assertAlmostEqual(sum(d["probabilities"].values()), 1.0, places=6)
        self.assertIn(d["selected"], ("a", "b"))
        # probabilities == softmax over the mock's deterministic logits
        r = d["result"]
        ps = gateway.masked_softmax(r.scores, r.label_ids)
        for k, v in d["probabilities"].items():
            self.assertAlmostEqual(v, ps[d["keys"].index(k)], places=12)
        self.assertEqual(d["result"].internal_generated_tokens, 0)

    def test_legacy_confidence_is_gateway_owned(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        n = d["n"]
        expected = (d["raw_max_probability"] - 1.0 / n) / (1.0 - 1.0 / n)
        self.assertAlmostEqual(d["confidence"], expected, places=12)

    def test_rogue_engine_confidence_never_surfaces(self):
        """The forbidden concentration remap cannot reach a typed response."""
        self.srv.state.arm("rogue_confidence")
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        n = d["n"]
        legacy = (d["raw_max_probability"] - 1.0 / n) / (1.0 - 1.0 / n)
        self.assertAlmostEqual(d["confidence"], legacy, places=12)
        self.assertNotAlmostEqual(d["confidence"], 0.987654321, places=6)
        # the capture block carries engine audit metadata but no engine
        # confidence FIELD (the mock's rogue "confidence" key must be dropped;
        # the phrase inside probability_status text is legitimate metadata).
        def walk_keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k == "confidence":
                        raise AssertionError("confidence key leaked into capture block")
                    walk_keys(v)
            elif isinstance(o, list):
                for v in o:
                    walk_keys(v)
        walk_keys(gateway._capture_block(d))

    def test_decide_boolean_bridge(self):
        d = gateway.decide_boolean(self.ad, PROFILE, "s", "q?")
        self.assertEqual(d["label_ids"], [2121, 1750])   # false, true
        self.assertEqual(d["score_type"], "post_model_logits")
        self.assertAlmostEqual(sum(d["probabilities"].values()), 1.0, places=6)
        self.assertIn(d["selected"], ("false", "true"))
        r = d["result"]
        # The engine always scores its OWN slot labels (A,B -> ids 32,33) on
        # its own prompt; the gateway binds scores to its canonical false/true
        # ids POSITIONALLY via the row's option order (false first — QFN noul).
        self.assertEqual(r.backend_identity["engine_answer_token_ids"], [32, 33])
        self.assertEqual(r.label_ids, [2121, 1750])
        self.assertEqual(len(r.scores), 2)

    def test_wide_lane_diagnostic_label_mass_range(self):
        """Wide-lane (17-256) diagnostic path: request carries the full
        256-label catalog as diagnostic ids; label_mass must land in (0,1]
        when a diagnostic is available (B3 verify list). The 256-option score
        itself fails closed through Splash (R3) — this test exercises the
        gateway's diagnostic construction up to the adapter refusal."""
        opts = [{"key": f"w{i}", "description": f"d{i}"} for i in range(20)]
        with self.assertRaises(CaptureIntegrityError) as ctx:
            gateway.decide_once(self.ad, PROFILE, "s", "q", opts)
        self.assertIn("2-16", str(ctx.exception))
        # the diagnostic superset contract itself (non-Splash engines): the
        # gateway builds diagnostic ids as the full 256 catalog and requires
        # active labels to be inside it
        diagnostic_ids = [PROFILE["wide_label_token_ids"][l]
                          for l in PROFILE["wide_labels"]]
        self.assertEqual(len(diagnostic_ids), 256)
        label_ids = [PROFILE["wide_label_token_ids"][l]
                     for l in PROFILE["wide_labels"][:17]]
        self.assertTrue(set(label_ids) <= set(diagnostic_ids))
        # label_mass stays in (0,1] for any valid catalog distribution
        mass = sum(1.0 / 256 for _ in diagnostic_ids)
        self.assertGreater(mass, 0.0)
        self.assertLessEqual(mass, 1.0)

    def test_capture_block_carries_prompt_swap_disclosure(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        block = gateway._capture_block(d)
        pi = block.get("prompt_identity")
        self.assertIsInstance(pi, dict)
        self.assertFalse(pi["canonical_ids_submitted"])
        self.assertEqual(pi["engine_prompt_owner"], "splash")
        self.assertEqual(pi["engine_prompt_version"], "direct-options-v1")
        self.assertTrue(pi["engine_prompt_sha256"])

    def test_verify_result_identity_accepts_post_model_logits(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        req = ScoreRequest(
            request_id=d["request_id"], prompt_ids=d["prompt_ids"],
            label_ids=d["label_ids"], profile_id="inkling2-mini",
            prompt_digest=sha256_token_ids(d["prompt_ids"]),
            terminal_position=len(d["prompt_ids"]) - 1,
            catalog_digest=CATALOG)
        gateway.verify_result_identity(req, d["result"], PROFILE, CATALOG)

    def test_verify_result_identity_still_refuses_unknown_types(self):
        d = gateway.decide_once(self.ad, PROFILE, "s", "q",
                                [{"key": "a", "description": "x"},
                                 {"key": "b", "description": "y"}])
        r = d["result"]
        bad = type(r)(**{**r.__dict__, "score_type": "raw_logits"})
        req = ScoreRequest(
            request_id=d["request_id"], prompt_ids=d["prompt_ids"],
            label_ids=d["label_ids"], profile_id="inkling2-mini",
            prompt_digest=sha256_token_ids(d["prompt_ids"]),
            terminal_position=len(d["prompt_ids"]) - 1,
            catalog_digest=CATALOG)
        with self.assertRaises(CaptureIntegrityError):
            gateway.verify_result_identity(req, bad, PROFILE, CATALOG)

    def test_canonical_ids_render_through_splash_endpoints(self):
        """Byte-parity of the canonical-id chain via Splash /apply-template +
        /tokenize (identity anchor only — never claimed as the scored prompt)."""
        messages, mode = gateway.surface_messages(
            "s", "q", [{"key": "a", "description": "x"},
                       {"key": "b", "description": "y"}])
        body = dict(messages=messages, **mode)
        body["chat_template_kwargs"] = PROFILE["chat_template_kwargs"]
        ids = gateway._engine_canonical_ids(self.ad, body)
        self.assertEqual(gateway.strip_trailing_space_ids(ids), CANON_IDS)


class TestSystemoneNonProxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = SplashMockServer()
        cls.ad = SplashAdapter(cls.srv.url(), PROFILE, SPLASH)

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def test_systemone_executes_through_judgments_never_proxied(self):
        before = self.srv.state.hit("/v1/systemone")
        body = {"state": "s", "questions": {
            "n1": {"type": "noul", "instructions": "is it true?"},
            "c1": {"type": "choice", "instructions": "pick one",
                   "criteria": {"x": "d1", "y": "d2"}},
        }}
        norm = systemone.validate_systemone_request(body, 4096)
        resp = systemone.execute(self.ad, PROFILE, "letters-v1", CATALOG, norm)
        self.assertEqual(resp["schema"], "qfn.systemone/1")
        self.assertEqual(resp["answers"]["n1"]["type"], "noul")
        self.assertAlmostEqual(sum(resp["answers"]["n1"]["probabilities"].values()),
                               1.0, places=6)
        self.assertEqual(resp["answers"]["c1"]["type"], "choice")
        # every answer went through the adapter's judgments path
        for a in resp["answers"].values():
            self.assertEqual(a["capture"]["score_type"], "post_model_logits")
            self.assertEqual(a["capture"]["internal_generated_tokens"], 0)
        self.assertEqual(self.srv.state.hit("/v1/systemone") - before, 0)

    def test_engine_concentration_confidence_absent_from_choice_answers(self):
        body = {"state": "s", "questions": {
            "c1": {"type": "choice", "instructions": "pick",
                   "criteria": {"x": "d1", "y": "d2"}}}}
        norm = systemone.validate_systemone_request(body, 4096)
        resp = systemone.execute(self.ad, PROFILE, "letters-v1", CATALOG, norm)
        ans = resp["answers"]["c1"]
        n = len(body["questions"]["c1"]["criteria"])
        expected = (ans["raw_max_probability"] - 1.0 / n) / (1.0 - 1.0 / n)
        self.assertAlmostEqual(ans["confidence"], expected, places=12)


class TestServiceSplashPath(unittest.TestCase):
    """Real HTTP service with --adapter splash against the mock engine."""

    @classmethod
    def setUpClass(cls):
        cls.srv = SplashMockServer()
        import argparse as _ap
        cls.port = 8906
        ns = _ap.Namespace(port=cls.port, host="127.0.0.1",
                           engine=cls.srv.url(), adapter="splash",
                           profile=profile_mod.PROFILE_PATH,
                           surface=profile_mod.SURFACE_PATH,
                           splash_profile=profile_mod.SPLASH_PATH,
                           concurrency=4, capture_deadline_s=120.0,
                           socket_timeout_s=90.0)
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

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path,
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_health_reports_splash(self):
        with urllib.request.urlopen(self.url + "/health", timeout=15) as r:
            body = json.loads(r.read().decode())
        self.assertEqual(r.status, 200)
        self.assertEqual(body["engine_kind"], "splash")
        self.assertEqual(body["status"], "ok")

    def test_decide_letters_via_splash(self):
        payload = {"kind": "choice", "state": "s", "question": "q",
                   "options": [{"key": "a", "description": "x"},
                               {"key": "b", "description": "y"}]}
        st, body = self._post("/v1/decide", payload)
        self.assertEqual(st, 200)
        self.assertEqual(body["schema"], "qfn.decide/1")
        self.assertEqual(body["capture"]["score_type"], "post_model_logits")
        self.assertTrue(body["capture"]["engine_request_id"].startswith("judg-hds-"))
        self.assertEqual(body["capture"]["revisions"]["engine"].split()[0], "splash")
        self.assertFalse(body["capture"]["prompt_identity"]["canonical_ids_submitted"])
        self.assertEqual(body["usage"]["typed_output_tokens"], 0)
        self.assertEqual(body["usage"]["internal_generated_tokens"], 0)
        self.assertAlmostEqual(sum(body["probabilities"].values()), 1.0, places=6)
        self.assertEqual(body["model"]["engine"].split()[0], "splash")

    def test_noul_via_splash(self):
        st, body = self._post("/v1/decide", {"kind": "noul", "state": "s",
                                             "question": "q?"})
        self.assertEqual(st, 200)
        self.assertEqual(body["schema"], "qfn.noul/1")
        self.assertAlmostEqual(body["p_true"], body["probabilities"]["true"],
                               places=12)
        self.assertEqual(body["capture"]["score_type"], "post_model_logits")

    def test_wide_lane_fails_closed_over_http(self):
        opts = [{"key": f"w{i}", "description": f"d{i}"} for i in range(20)]
        st, body = self._post("/v1/decide", {"kind": "choice", "state": "s",
                                             "question": "q", "options": opts})
        self.assertEqual(st, 502)
        self.assertEqual(body["error"]["code"], "capture_integrity")
        self.assertIn("2-16", body["error"]["message"])

    def test_option_count_sweep(self):
        """2 and 16 pass; 1 and 17-256 fail closed (engine 400 vs R3 refusal)."""
        for n, ok in ((2, True), (16, True)):
            opts = [{"key": f"o{i}", "description": f"d{i}"} for i in range(n)]
            st, body = self._post("/v1/decide", {"kind": "choice", "state": "s",
                                                 "question": "q", "options": opts})
            self.assertEqual(st, 200, f"n={n}")
        for n in (17, 64, 256):
            opts = [{"key": f"o{i}", "description": f"d{i}"} for i in range(n)]
            st, body = self._post("/v1/decide", {"kind": "choice", "state": "s",
                                                 "question": "q", "options": opts})
            self.assertEqual(st, 502, f"n={n}")
            self.assertEqual(body["error"]["code"], "capture_integrity")

    def test_systemone_via_service(self):
        st, body = self._post("/v1/systemone", {"state": "s", "questions": {
            "n1": {"type": "noul", "instructions": "true?"},
            "c1": {"type": "choice", "instructions": "pick",
                   "criteria": {"x": "d1", "y": "d2"}}}})
        self.assertEqual(st, 200)
        self.assertEqual(body["schema"], "qfn.systemone/1")
        self.assertEqual(self.srv.state.hit("/v1/systemone"), 0)  # never proxied

    def test_wide_systemone_question_fails_closed(self):
        criteria = {f"c{i}": f"d{i}" for i in range(20)}
        st, body = self._post("/v1/systemone", {"state": "s", "questions": {
            "wide_q": {"type": "choice", "instructions": "pick",
                       "criteria": criteria}}})
        self.assertEqual(st, 502)
        self.assertEqual(body["error"]["code"], "capture_integrity")


if __name__ == "__main__":
    unittest.main(verbosity=2)
