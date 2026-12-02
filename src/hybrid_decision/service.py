#!/usr/bin/env python3
"""hybrid_decision HTTP service (stdlib http.server; no runtime deps).

Endpoints:
  GET  /health            gateway readiness (engine /health + profile/catalog load)
  POST /v1/decide         typed choice 2..256 (letters | wide) + noul bridge
  POST /v1/systemone      Jev-shaped multi-question (noul + choice, atomic)

Run:
  python3 -m src.hybrid_decision.service --port 8892 --engine http://localhost:8891

Error classes preserved from QFN (docs_api.md):
  400 malformed JSON/framing; 422 schema/limits; 429 concurrency full;
  502 engine transport / capture-integrity; 503 backend unavailable or
  capture_refused; 504 capture deadline elapsed.
"""
import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_SRC)
for _p in (_SRC, _ROOT, os.path.join(_ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hybrid_decision import gateway, profile as profile_mod, systemone  # noqa: E402
from hybrid_decision.calibration import CalibratorRegistry              # noqa: E402
from hybrid_decision.engine_adapter import (ADAPTERS, AdapterError,            # noqa: E402
                                            CaptureIntegrityError,
                                            LlamaCppAdapter, VllmAdapter,
                                            NotImplementedBackend)

GATEWAY_VERSION = "hybrid_decision/0.1.0 (W2)"
DEFAULT_CAPTURE_DEADLINE_S = 120.0
DEFAULT_SOCKET_TIMEOUT_S = 90.0


class AppState:
    def __init__(self, args):
        self.args = args
        self.profile = profile_mod.load_profile(args.profile)
        self.surface = profile_mod.load_surface(args.surface)
        self.catalog_digest = profile_mod.catalog_digest(self.profile)
        if args.adapter == "vllm":
            self.adapter = VllmAdapter(args.engine, self.profile, args.socket_timeout_s)
        elif args.adapter == "llamacpp-native":
            # W4: native hybrid score task on the W4-patched llama-server
            from hybrid_decision.native_adapter import LlamaCppNativeAdapter
            self.adapter = LlamaCppNativeAdapter(args.engine, self.profile, args.socket_timeout_s)
        elif args.adapter == "splash":
            # W6 B2/B3: Splash judgments transport. The Splash capability map
            # (profiles/inkling2-mini/splash.json) is validated fail-closed
            # against the base profile (B1 pin) before any engine contact.
            from hybrid_decision.splash_adapter import SplashAdapter
            sp = profile_mod.load_splash_profile(getattr(args, "splash_profile",
                                                  profile_mod.SPLASH_PATH),
                                                 base=self.profile)
            self.adapter = SplashAdapter(args.engine, self.profile, sp)
        else:
            self.adapter = LlamaCppAdapter(args.engine, self.profile, args.socket_timeout_s)
        self.adapter_name = args.adapter
        self.sem = threading.Semaphore(args.concurrency)
        self.capture_deadline_s = args.capture_deadline_s
        # W7-B3 §3.4 clause 1: lazy calibrator registry (W4 pattern — nothing
        # read at startup; the issued-key register loads on first request).
        # A register/artifact problem degrades to honest "uncalibrated"
        # responses (fail-closed), never to a guessed calibration.
        self.cal_registry = CalibratorRegistry(self.profile)
        self.adapter_family = gateway.ADAPTER_FAMILY_BY_NAME.get(args.adapter)

    def acquire(self):
        if not self.sem.acquire(timeout=1.0):
            raise gateway.ConcurrencyFull(429, "typed_concurrency_full",
                                          "typed concurrency limit reached")
        return self.sem

    @staticmethod
    def release(tok):
        try:
            tok.release()
        except Exception:
            pass


def error_payload(status, code, message, request_id=None):
    body = {"error": {"status": status, "code": code, "message": message}}
    if request_id:
        body["error"]["request_id"] = request_id
    return body


class Handler(BaseHTTPRequestHandler):
    server_version = "hybrid_decision/0.1.0"
    protocol_version = "HTTP/1.1"
    app: "AppState | None" = None  # set in main() before serving
    server_start = time.time()

    def log_message(self, fmt, *a):        # concise stderr access log
        sys.stderr.write("[hd-gateway] %s - %s\n" % (self.address_string(), fmt % a))

    # ------------------------------------------------------------ helpers --
    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise gateway.HTTPError(400, "malformed_json", "request body is not valid JSON")
        return body, len(raw)

    def _send(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------ routes --
    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/health/"):
            try:
                ok = self.app.adapter.health()
            except Exception:
                ok = False
            payload = {
                "status": "ok" if ok else "degraded",
                "gateway": GATEWAY_VERSION,
                "engine": self.app.adapter.base,
                "engine_kind": self.app.adapter_name,
                "profile_id": self.app.profile["profile_id"],
                "frozen_surface": self.app.surface["decision"],
                "catalog_digest": self.app.catalog_digest,
                "uptime_s": round(time.time() - Handler.server_start, 1),
            }
            self._send(200 if ok else 503, payload)
            return
        if self.path.rstrip("/") == "/":
            self._send(200, {"service": "hybrid_decision", "version": GATEWAY_VERSION,
                             "endpoints": ["POST /v1/decide", "POST /v1/systemone",
                                           "GET /health"]})
            return
        self._send(404, error_payload(404, "not_found", f"no route {self.path}"))

    def do_POST(self):
        path = self.path.rstrip("/")
        if path not in ("/v1/decide", "/v1/systemone"):
            self._send(404, error_payload(404, "not_found", f"no route {self.path}"))
            return
        app = self.app
        request_id = None
        tok = None
        t0 = time.monotonic()
        try:
            body, nbytes = self._read_json()
            if path == "/v1/decide":
                req = gateway.validate_choice_request(body, nbytes)
            else:
                req = systemone.validate_systemone_request(body, nbytes)
            if not app.adapter.health():
                raise gateway.HTTPError(503, "backend_unavailable",
                                        f"engine at {app.adapter.base} is not healthy")
            tok = app.acquire()
            if path == "/v1/decide":
                status, payload = self._decide(req, body_seed=req.get("seed"))
            else:
                status, payload = self._systemone(req)
        except gateway.ConcurrencyFull as e:
            status, payload = e.status, error_payload(e.status, e.code, e.message)
        except gateway.DeadlineExceeded as e:
            status, payload = e.status, error_payload(e.status, e.code, e.message, request_id)
        except gateway.HTTPError as e:
            status, payload = e.status, error_payload(e.status, e.code, e.message, request_id)
        except CaptureIntegrityError as e:
            status, payload = 502, error_payload(502, "capture_integrity", str(e), request_id)
        except AdapterError as e:
            status, payload = 502, error_payload(502, "backend_error", str(e), request_id)
        except NotImplementedBackend as e:
            status, payload = 503, error_payload(503, "backend_unavailable", str(e))
        except Exception as e:  # pragma: no cover - defensive
            status, payload = 500, error_payload(500, "internal_error", f"{type(e).__name__}: {e}")
        finally:
            if tok:
                app.release(tok)
        try:
            self._send(status, payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---------------------------------------------------------- handlers --
    def _decide(self, req, body_seed=None):
        app = self.app
        assert app is not None   # set in main() before serving (Handler.app)
        t0 = time.monotonic()
        if req["kind"] == "noul":
            request_id = gateway.mint_request_id("noul", 2)
            dl = time.monotonic() + app.capture_deadline_s
            d = gateway.decide_boolean(app.adapter, app.profile, req["state"],
                                       req["question"], deadline=dl, deadline_active=True,
                                       request_id=request_id)
            resp = gateway.noul_response(d, app.profile, app.surface["decision"],
                                         app.catalog_digest,
                                         elapsed_ms=(time.monotonic() - t0) * 1000.0)
            return 200, resp
        deadline_ms = req.get("deadline_ms")
        budget = (deadline_ms / 1000.0) if deadline_ms else app.capture_deadline_s
        budget = min(budget, DEFAULT_CAPTURE_DEADLINE_S)
        dl = time.monotonic() + budget
        n = len(req["options"])
        request_id = gateway.mint_request_id("choice" if n <= gateway.LETTERS_MAX else "wide", n)
        d = gateway.decide_once(app.adapter, app.profile, req["state"], req["question"],
                                req["options"], deadline=dl, deadline_active=True,
                                request_id=request_id,
                                registry=app.cal_registry,
                                adapter_family=app.adapter_family)
        resp = gateway.choice_response(d, app.profile, app.surface["decision"],
                                       app.catalog_digest,
                                       elapsed_ms=(time.monotonic() - t0) * 1000.0,
                                       seed=body_seed)
        return 200, resp

    def _systemone(self, req):
        app = self.app
        assert app is not None   # set in main() before serving (Handler.app)
        resp = systemone.execute(app.adapter, app.profile, app.surface["decision"],
                                 app.catalog_digest, req, app.capture_deadline_s,
                                 registry=app.cal_registry,
                                 adapter_family=app.adapter_family)
        return 200, resp


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, app):
        self.app = app
        super().__init__(addr, handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8892)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--engine", default="http://localhost:8891")
    ap.add_argument("--adapter", default="llamacpp",
                    choices=sorted(ADAPTERS.keys() | {"llamacpp-native", "splash"}))
    ap.add_argument("--profile", default=profile_mod.PROFILE_PATH)
    ap.add_argument("--surface", default=profile_mod.SURFACE_PATH)
    ap.add_argument("--splash-profile", default=profile_mod.SPLASH_PATH,
                    help="Splash capability map (W6; used with --adapter splash)")
    ap.add_argument("--concurrency", type=int, default=gateway.MAX_CONCURRENCY)
    ap.add_argument("--capture-deadline-s", type=float, default=DEFAULT_CAPTURE_DEADLINE_S)
    ap.add_argument("--socket-timeout-s", type=float, default=DEFAULT_SOCKET_TIMEOUT_S)
    args = ap.parse_args(argv)

    if args.adapter not in ADAPTERS:
        if args.adapter == "llamacpp-native":
            # W4: the native hybrid score task lives in its own module (circular-
            # import ordering, see engine_adapter) — register it lazily here so
            # the ADAPTERS guard accepts it.
            from hybrid_decision.native_adapter import LlamaCppNativeAdapter
            ADAPTERS["llamacpp-native"] = LlamaCppNativeAdapter
        elif args.adapter == "splash":
            # W6 B2: the Splash adapter lives in its own module (imports the
            # pinned B1 constants) — register lazily like llamacpp-native.
            from hybrid_decision.splash_adapter import SplashAdapter
            ADAPTERS["splash"] = SplashAdapter
        else:
            print(f"adapter {args.adapter!r} is not registered — see logs/w2-report.md", file=sys.stderr)
            return 3
    app = AppState(args)
    Handler.app = app
    srv = GatewayServer((args.host, args.port), Handler, app)
    print(f"hybrid_decision gateway {GATEWAY_VERSION} on {args.host}:{args.port} "
          f"engine={args.engine} adapter={args.adapter} profile={app.profile['profile_id']} "
          f"surface={app.surface['decision']} catalog={app.catalog_digest[:16]}...", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
