"""One port, two surfaces: text and decisions behind a single address.

Same shape as the QFN hybrid router that ran on the earlier engine:

    /v1/decide      -> decision service   (typed choice, 2..256 options)
    /v1/systemone   -> decision service   (Jev-shaped multi-question)
    everything else -> the model engine   (/v1/chat/completions, /v1/completions, /v1/models)

One process to expose, one port to firewall, one address for clients. The decision
service and the engine stay separate processes because the decision service needs to
read logits while the engine keeps serving text; this router just puts them behind the
same door.

Streaming responses (SSE from chat completions) are passed through unbuffered.

    python3 -m hybrid_decision.router \
        --port 8080 \
        --engine http://127.0.0.1:8896 \
        --decisions http://127.0.0.1:8898

No dependencies outside the standard library.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DECISION_PATHS = ("/v1/decide", "/v1/systemone")

# Hop-by-hop headers must not be forwarded (RFC 7230 6.1).
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
}


class Router(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine = "http://127.0.0.1:8896"
    decisions = "http://127.0.0.1:8898"
    verbose = False

    # ---------------------------------------------------------------- helpers --
    @staticmethod
    def _split(url):
        u = urllib.parse.urlsplit(url)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "https" else 80)
        return host, port, (u.scheme == "https")

    def _upstream_for(self, path):
        base = self.decisions if path in DECISION_PATHS else self.engine
        return base, self._split(base)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else None

    def _forward(self, method, path, body):
        base, (host, port, tls) = self._upstream_for(path)
        conn = (http.client.HTTPSConnection(host, port, timeout=600) if tls
                else http.client.HTTPConnection(host, port, timeout=600))
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in HOP_BY_HOP and k.lower() != "host"}
        headers["Host"] = urllib.parse.urlsplit(base).netloc
        if body is not None:
            headers["Content-Length"] = str(len(body))

        t0 = time.monotonic()
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            self._fail(502, "upstream_unreachable",
                       f"{urllib.parse.urlsplit(base).netloc} refused or dropped: {e}")
            return

        streaming = "text/event-stream" in (resp.getheader("Content-Type") or "")
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in HOP_BY_HOP and k.lower() != "content-length":
                self.send_header(k, v)
        if streaming:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    chunk = resp.read(1024)
                    if not chunk:
                        break
                    self.wfile.write(b"%X\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                conn.close()
        else:
            data = resp.read()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass
            conn.close()
        if self.verbose:
            where = "decisions" if path in DECISION_PATHS else "engine"
            sys.stderr.write(f"{method} {path} -> {where} {resp.status} "
                             f"{(time.monotonic() - t0) * 1000:.0f}ms\n")

    def _fail(self, status, code, message):
        payload = json.dumps({"error": {"code": code, "message": message}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------------ verbs --
    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/healthz", "/"):
            payload = json.dumps({
                "status": "ok",
                "surfaces": {"decisions": list(DECISION_PATHS), "engine": "everything else"},
                "engine": self.engine, "decisions": self.decisions,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self._forward("GET", path, None)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        self._forward("POST", path, self._body())

    def log_message(self, fmt, *args):  # keep the default access log quiet
        if self.verbose:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main(argv=None):
    ap = argparse.ArgumentParser(description="single-port text + decisions router")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--engine", default="http://127.0.0.1:8896")
    ap.add_argument("--decisions", default="http://127.0.0.1:8898")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    Router.engine = a.engine.rstrip("/")
    Router.decisions = a.decisions.rstrip("/")
    Router.verbose = a.verbose
    srv = ThreadingHTTPServer((a.host, a.port), Router)
    srv.daemon_threads = True
    sys.stderr.write(f"router on http://{a.host}:{a.port}  engine={Router.engine}  "
                     f"decisions={Router.decisions}\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
