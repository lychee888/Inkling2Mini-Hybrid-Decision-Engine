"""Backend-neutral score-task interface + llama.cpp adapter (handoff §5 modules 3-4).

The gateway never talks to an engine directly; it submits a ScoreRequest to an
adapter and receives a ScoreResult. The adapter owns transport only — it never
owns confidence semantics, option keys, or lane selection.

The llama.cpp adapter reuses the W1 reference scorer's verified capture path
(tools/reference_scorer.py, committed d09a80b): /apply-template -> /tokenize
(parse_special) -> /completion with a token-array prompt, n_probs=n_vocab,
n_predict=1. It extends that path with the handoff §5 ScoreRequest/ScoreResult
identity chain (request id echo, prompt digest, terminal position) and a
phase-spanning deadline. vLLM (spark2 :8896) is a PENDING stub — see W3.
"""
import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

# Reuse the W1 reference scorer (frozen surface + verified capture semantics).
import sys as _sys
_TOOLS = None


def _tools_path():
    global _TOOLS
    if _TOOLS is None:
        import os
        _TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "tools")
        if _TOOLS not in _sys.path:
            _sys.path.insert(0, _TOOLS)
    return _TOOLS


_tools_path()
import reference_scorer as rs  # noqa: E402  (W1 artifact — reuse, do not reimplement)


class AdapterError(RuntimeError):
    """Transport failure talking to the engine (maps to 502)."""


class CaptureIntegrityError(RuntimeError):
    """Capture failed an integrity check — no probabilities may be returned (502)."""


class NotImplementedBackend(RuntimeError):
    """Adapter interface exists but the backend is not implemented yet (503)."""


@dataclass
class ScoreRequest:
    """Internal score task (handoff §5 required fields)."""
    request_id: str                 # gateway-minted, unique, never recycled
    prompt_ids: list                # canonical prompt token ids
    label_ids: list                 # ordered label token ids (active, in option order)
    profile_id: str                 # model/profile identity
    prompt_digest: str              # gateway-computed digest of prompt_ids
    terminal_position: int          # scored position (== len(prompt_ids) - 1)
    score_type: str = "raw_logprobs"
    catalog_digest: str = ""
    template_digest: str = ""
    cache_isolation_key: str = ""   # explicit cache isolation selection (optional)
    diagnostic_label_ids: list = field(default_factory=list)  # e.g. full 256-label catalog
    deadline: float = 0.0           # monotonic deadline for the whole acquisition
    deadline_active: bool = False
    # W6 B2: engine-specific payload built by the gateway (e.g. the Splash
    # judgment row {id, state, question, options}). Unused by the llama.cpp /
    # vLLM / native adapters; Splash refuses to score without it (fail closed).
    engine_payload: dict = field(default_factory=dict)

    def remaining_s(self):
        if not self.deadline_active:
            return 300.0
        return max(0.0, self.deadline - time.monotonic())


@dataclass
class ScoreResult:
    """Internal score result (handoff §5 required fields)."""
    request_id: str                 # echoed gateway request id
    engine_request_id: str          # adapter-minted engine-facing id
    backend_identity: dict = field(default_factory=dict)   # task/slot/attempt ids
    prompt_digest: str = ""
    prompt_len: int = 0
    terminal_position: int = 0
    label_ids: list = field(default_factory=list)
    scores: list = field(default_factory=list)   # per-label, ordered
    score_type: str = "raw_logprobs"
    revisions: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    internal_generated_tokens: int = 0
    executed_loop_count: int = 3    # Inkling core passes (48 visits / 16 core layers)
    verification: dict = field(default_factory=dict)
    diagnostic: dict = field(default_factory=dict)   # label-id -> raw logprob (optional)
    diagnostic_complete: bool | None = None


def sha256_token_ids(ids):
    """Prompt digest — byte-identical to the W1 scorer's prompt_token_sha256."""
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:32]


class LlamaCppAdapter:
    """Gateway-side capture on a stock llama-server (W1 path, verified live).

    The request-scoped result channel is the synchronous /completion response
    itself: one score task = one HTTP request, so no global "last logits" state
    can leak across requests. Prompt-position logprobs are not exposed on this
    build; capture works because n_predict=1 makes the first generated position
    identical to the end-of-prompt position. That invariant is asserted, not
    assumed (see _verify).
    """

    engine_name = "llama.cpp"
    prefix = "hd"           # engine_request_id prefix (QFN uses qfn-*)
    score_type = "raw_logprobs"
    internal_generated_tokens = 1   # n_predict=1, scheduled and discarded

    def __init__(self, base_url, profile, socket_timeout_s=90.0):
        self.base = base_url.rstrip("/")
        self.profile = profile
        self.socket_timeout_s = socket_timeout_s
        self.n_vocab_padded = profile["n_vocab_padded"]

    # ---------------------------------------------------------------- transport --
    def _post(self, path, payload, timeout):
        try:
            return rs.post(self.base, path, payload, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:300]
            except Exception:
                pass
            raise AdapterError(f"{path} HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise AdapterError(f"{path} transport failure: {e}") from e

    def health(self, timeout=10.0):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    # -------------------------------------------------------------- score task --
    def capture_payload(self, prompt_ids):
        """Identical request shape to W1 rs.capture_full_vocab (verified by test).

        W1 payload: token-array prompt on /completion, n_probs=n_vocab,
        n_predict=1, temperature=0, cache_prompt=false. No logit_bias, no
        grammar — those would modify the distribution being measured.
        """
        return {
            "prompt": list(prompt_ids),
            "n_probs": self.n_vocab_padded,
            "n_predict": self.internal_generated_tokens,
            "temperature": 0.0,
            "cache_prompt": False,
        }

    def score(self, req):
        if req.score_type != self.score_type:
            raise CaptureIntegrityError(f"unsupported score_type {req.score_type!r}")
        # Integrity precondition: gateway digest must describe the submitted ids.
        if sha256_token_ids(req.prompt_ids) != req.prompt_digest:
            raise CaptureIntegrityError("gateway prompt digest mismatch before dispatch")
        if req.terminal_position != len(req.prompt_ids) - 1:
            raise CaptureIntegrityError("terminal position is not the end-of-prompt position")
        if req.label_ids and len(set(req.label_ids)) != len(req.label_ids):
            raise CaptureIntegrityError("duplicate label ids in request")

        engine_request_id = f"cmpl-{self.prefix}-{req.request_id}-0"
        t0 = time.monotonic()
        timeout = min(self.socket_timeout_s, max(1.0, req.remaining_s()))
        try:
            resp = self._post("/completion", self.capture_payload(req.prompt_ids), timeout)
        except AdapterError:
            if req.deadline_active and time.monotonic() >= req.deadline:
                raise          # deadline elapsed -> gateway maps to 504
            raise              # otherwise 502 backend_error
        t_transport = (time.monotonic() - t0) * 1000.0
        if req.deadline_active and time.monotonic() >= req.deadline:
            raise AdapterError("capture response arrived at/after the deadline")

        # -------------------------------------------- capture verification chain --
        probs_entries = resp.get("completion_probabilities")
        if not probs_entries or not isinstance(probs_entries, list):
            raise CaptureIntegrityError("no completion_probabilities in capture response")
        if len(probs_entries) != self.internal_generated_tokens:
            raise CaptureIntegrityError(
                f"expected exactly {self.internal_generated_tokens} probability row(s), got {len(probs_entries)}")
        top = probs_entries[0].get("top_logprobs")
        if not top:
            raise CaptureIntegrityError("empty top_logprobs row")
        ids = [e["id"] for e in top]
        lps = [e["logprob"] for e in top]
        if len(set(ids)) != len(ids):
            raise CaptureIntegrityError("duplicate token ids in capture")
        if any((x != x) or x == float("-inf") for x in lps):
            raise CaptureIntegrityError("NaN/-inf in captured logprobs")

        # Echoed prompt metadata from the engine (tokens_evaluated / n_prompt_tokens).
        tok_eval = resp.get("tokens_evaluated")
        n_prompt = resp.get("n_prompt_tokens")
        if tok_eval is not None and tok_eval != len(req.prompt_ids):
            raise CaptureIntegrityError(
                f"engine tokens_evaluated={tok_eval} != prompt length {len(req.prompt_ids)}")
        if n_prompt is not None and n_prompt != len(req.prompt_ids):
            raise CaptureIntegrityError(
                f"engine n_prompt_tokens={n_prompt} != prompt length {len(req.prompt_ids)}")

        # Missing label ids fail the request (a valid label may be absent from a
        # top-N list — that is why full-vocab capture is used).
        lp_map = dict(zip(ids, lps))
        missing = [t for t in req.label_ids if t not in lp_map]
        if missing:
            raise CaptureIntegrityError(f"active label ids missing from capture: {missing[:8]}")

        # Terminal-position invariant: with n_predict=1 the single probability row
        # is the distribution at the first generated position == end-of-prompt.
        # If the server ever reports a different generation count, refuse.
        if resp.get("n_predicted") is not None and resp["n_predicted"] != self.internal_generated_tokens:
            raise CaptureIntegrityError("engine generated more than the scheduled internal token")

        scores = [lp_map[t] for t in req.label_ids]
        diagnostic_scores = [lp_map[t] for t in req.diagnostic_label_ids
                             if t in lp_map] if req.diagnostic_label_ids else []
        diagnostic_complete = (len(diagnostic_scores) == len(req.diagnostic_label_ids)
                               if req.diagnostic_label_ids else None)
        backend_identity = {k: resp[k] for k in ("id_slot", "id_task", "index", "timings")
                            if k in resp}
        if isinstance(backend_identity.get("timings"), dict):
            backend_identity["timings"] = {
                "prompt_ms": backend_identity["timings"].get("prompt_ms"),
                "generation_ms": backend_identity["timings"].get("generation_ms"),
                "predicted_ms": backend_identity["timings"].get("predicted_ms"),
                "predicted_n": backend_identity["timings"].get("predicted_n"),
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
            diagnostic=dict(zip(req.diagnostic_label_ids, diagnostic_scores))
            if req.diagnostic_label_ids else {},
            diagnostic_complete=diagnostic_complete,
            revisions={
                "model_profile": self.profile.get("profile_id"),
                "weights_sha256": self.profile.get("weights", {}).get("sha256"),
                "tokenizer_sha256": self.profile.get("tokenizer_sha256"),
                "chat_template_sha256": self.profile.get("chat_template_sha256"),
                "engine": "llama.cpp llama-server (stock, gateway-side capture)",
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
            },
        )


class VllmAdapter:
    """Gateway-side capture on a stock vLLM OpenAI server (W3, spark2 :8896).

    Engine: Inkling-2-Mini NVFP4 via vLLM 0.34.1rc1.dev337+g87d2ad0e7 with
    ``--max-logprobs 200058`` (W3 bring-up, logs/w3-spark2-bringup.md). The
    serving stack is never reconfigured from here — read-only HTTP only.

    Capture primitive (measured, not assumed — W3 probes):

    - **Full-vocab log-softmax at the end-of-prompt position**:
      ``POST /v1/completions`` with a token-array prompt, ``max_tokens=1``,
      ``temperature=0``, ``logprobs=200058`` (server cap lifted by
      ``--max-logprobs 200058``), no logit_bias/allowed_token_ids (both leave
      the returned logprobs raw, per bring-up §5d/§5e). With max_tokens=1 the
      single ``top_logprobs`` row is the distribution at the first generated
      position == end-of-prompt — the same invariant LlamaCppAdapter asserts
      with n_predict=1, and it is verified against the engine echo
      (``usage.prompt_tokens`` == len(prompt_ids)), not assumed.
    - **Client-side masking is the masking path.** vLLM's
      ``allowed_token_ids`` restricts sampling only and never touches the
      returned distribution (bring-up §5d), so the adapter captures the full
      vocab and the gateway masks over the label ids (masked_softmax).
    - **Token identity across the string-keyed capture**: the completions-path
      ``top_logprobs`` rows map decoded token *strings* to logprobs. The
      adapter resolves every label id to its server-side decoded string once
      per process via ``/v1/completions {prompt:[<label ids>],
      prompt_logprobs:0}`` (echo-free; ~0.15 s for 258 ids) and verifies
      position↔id correspondence. Two vocab strings are ambiguous ('' from
      1995 byte-fallback ids, U+FE0F from 24 ids) but **no label piece
      collides with any vocab id** (258/258 unique, server-decoded == vocab
      piece), so the string→logprob lookup is exact for the label set.
    - **No undecodable-token loss for labels**: the completions encoder drops
      ~2017 undecodable special/byte tokens (198,041 of 200,058 entries), but
      the dropped ids are byte-fallbacks/specials — none is a label id, and
      any label absent from a capture row fails closed.
    - **Canonical rendering**: vLLM applies the model's own chat template
      server-side under ``/tokenize`` (messages + chat_template_kwargs).
      On the frozen surface the rendered ids truncated at the last
      ``<|message_model|><|content_text|>`` opener (200004) are byte-identical
      to the llama.cpp canonical ids (W3 report §2), so the dev-set numbers
      are cross-engine comparable. The raw render appends
      ``<|end_message|><|content_model_end_sampling|>`` after the assistant
      turn — the same trailing-garbage sharp edge as llama.cpp's space token
      220 (W1 §7.3), handled by truncation, never by relying on trailing
      whitespace tokens surviving.
    """

    engine_name = "vllm"
    prefix = "hdv"         # engine_request_id prefix (llama.cpp uses hd-*)
    score_type = "raw_logprobs"
    internal_generated_tokens = 1   # max_tokens=1, sampled and discarded

    # Hard cap the server was launched with (bring-up §4). A capture asking
    # for more would 400; the adapter asserts the profile fits below it.
    SERVER_MAX_LOGPROBS = 200058

    def __init__(self, base_url, profile, socket_timeout_s=90.0, model_name=None):
        self.base = base_url.rstrip("/")
        self.profile = profile
        self.socket_timeout_s = socket_timeout_s
        self.model_name = model_name or profile.get("served_model_name", "inkling-2-mini")
        n_unpadded = profile["n_vocab_unpadded"]
        if n_unpadded > self.SERVER_MAX_LOGPROBS:
            raise CaptureIntegrityError(
                f"n_vocab_unpadded {n_unpadded} exceeds server --max-logprobs "
                f"{self.SERVER_MAX_LOGPROBS}; full-vocab capture would 400")
        self._id2str = None          # lazy: label id -> server-decoded piece
        self._label_ids_requested = None

    # ---------------------------------------------------------------- transport --
    def _post(self, path, payload, timeout):
        try:
            return rs.post(self.base, path, payload, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:300]
            except Exception:
                pass
            raise AdapterError(f"{path} HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise AdapterError(f"{path} transport failure: {e}") from e

    def health(self, timeout=10.0):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    # ------------------------------------------------------- token identity --
    def _label_pieces(self, label_ids):
        """Resolve label ids to server-side decoded strings (cached per process).

        Uses prompt_logprobs=0 over the requested label ids: each echo-free
        entry is keyed by the decimal token id and carries decoded_token +
        rank, which the adapter checks against its own position accounting
        (entry position i must report prompt id i). This ties token identity
        to the engine that serves the capture rather than to a local tokenizer
        assumption.
        """
        need = [t for t in label_ids if t not in (self._id2str or {})]
        if need:
            unique = list(dict.fromkeys(need))
            resp = self._post("/v1/completions", {
                "model": self.model_name,
                "prompt": [220] + unique,   # 220 guards against a degenerate 1-token prompt
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": 0,
            }, 60.0)
            plp = resp.get("choices", [{}])[0].get("prompt_logprobs")
            if not isinstance(plp, list) or len(plp) != len(unique) + 1:
                raise CaptureIntegrityError(
                    f"prompt_logprobs echo shape mismatch: expected {len(unique) + 1} "
                    f"rows, got {len(plp) if isinstance(plp, list) else plp!r}")
            got = {}
            for pos, entry in enumerate(plp):
                expected_id = unique[pos - 1] if pos >= 1 else None
                if entry is None:               # position 0 carries no conditioning logprob
                    if expected_id is not None:
                        raise CaptureIntegrityError(
                            f"unexpected null prompt_logprobs row at position {pos}")
                    continue
                if not isinstance(entry, dict) or len(entry) != 1:
                    raise CaptureIntegrityError(
                        f"prompt_logprobs row {pos} is not a single-id dict: {entry!r}")
                (id_str, info), = entry.items()
                try:
                    tid = int(id_str)
                except (TypeError, ValueError):
                    raise CaptureIntegrityError(
                        f"prompt_logprobs row {pos} key {id_str!r} is not a token id")
                if expected_id is not None and tid != expected_id:
                    raise CaptureIntegrityError(
                        f"prompt_logprobs row {pos} reports id {tid}, expected {expected_id}")
                piece = (info or {}).get("decoded_token")
                if not isinstance(piece, str):
                    raise CaptureIntegrityError(
                        f"prompt_logprobs row {pos} has no decoded_token: {info!r}")
                got[tid] = piece
            if len(got) != len(unique):
                raise CaptureIntegrityError(
                    f"resolved {len(got)} label pieces for {len(unique)} ids")
            if self._id2str is None:
                self._id2str = {}
            self._id2str.update(got)
        return self._id2str

    # -------------------------------------------------------------- score task --
    def render_canonical_ids(self, body):
        """Engine-side canonical ids for a rendered surface body.

        vLLM applies the model's own chat template under /tokenize with
        messages + chat_template_kwargs; add_special_tokens=False mirrors the
        llama.cpp add_special=False path. The template appends
        <|end_message|><|content_model_end_sampling|> after the final
        assistant turn; the scored surface ends exactly at the LAST
        <|content_text|> opener (200004) that follows a <|message_model|>
        opener (200001) — i.e. the assistant text block opener — so the tail
        after the scored position is truncated. On the frozen surface the
        result is byte-identical to the llama.cpp canonical ids.
        """
        tok_body = dict(body)
        tok_body.setdefault("model", self.model_name)
        tok_body.pop("continue_final_message", None)   # llama.cpp-only mode key
        resp = self._post("/tokenize", tok_body, 30.0)
        ids = resp.get("tokens")
        if not isinstance(ids, list) or not ids:
            raise CaptureIntegrityError(f"/tokenize returned no tokens: {resp!r:.200}")
        return _truncate_assistant_text_tail(ids)

    def capture_payload(self, prompt_ids, want_prompt_logprobs=False):
        """Full-vocab capture request (completions path, token-array prompt)."""
        payload = {
            "model": self.model_name,
            "prompt": list(prompt_ids),
            "max_tokens": self.internal_generated_tokens,
            "temperature": 0.0,
            "logprobs": self.SERVER_MAX_LOGPROBS,
            "echo": False,
        }
        if want_prompt_logprobs:
            payload["prompt_logprobs"] = 0
        return payload

    def score(self, req):
        if req.score_type != self.score_type:
            raise CaptureIntegrityError(f"unsupported score_type {req.score_type!r}")
        # Integrity preconditions (same chain as LlamaCppAdapter).
        if sha256_token_ids(req.prompt_ids) != req.prompt_digest:
            raise CaptureIntegrityError("gateway prompt digest mismatch before dispatch")
        if req.terminal_position != len(req.prompt_ids) - 1:
            raise CaptureIntegrityError("terminal position is not the end-of-prompt position")
        if req.label_ids and len(set(req.label_ids)) != len(req.label_ids):
            raise CaptureIntegrityError("duplicate label ids in request")

        pieces = self._label_pieces(req.label_ids)   # engine-side token identity

        engine_request_id = f"cmpl-{self.prefix}-{req.request_id}-0"
        t0 = time.monotonic()
        timeout = min(self.socket_timeout_s, max(1.0, req.remaining_s()))
        try:
            resp = self._post("/v1/completions",
                              self.capture_payload(req.prompt_ids), timeout)
        except AdapterError:
            raise  # deadline handling identical to LlamaCppAdapter (gateway maps to 504)
        t_transport = (time.monotonic() - t0) * 1000.0
        if req.deadline_active and time.monotonic() >= req.deadline:
            raise AdapterError("capture response arrived at/after the deadline")

        # -------------------------------------------- capture verification chain --
        choices = resp.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise CaptureIntegrityError("capture response must carry exactly one choice")
        choice = choices[0]
        lp = choice.get("logprobs") or {}
        rows = lp.get("top_logprobs")
        if not isinstance(rows, list) or len(rows) != self.internal_generated_tokens:
            raise CaptureIntegrityError(
                f"expected exactly {self.internal_generated_tokens} probability row(s), "
                f"got {len(rows) if isinstance(rows, list) else rows!r}")
        row = rows[0]
        if not isinstance(row, dict) or not row:
            raise CaptureIntegrityError("empty top_logprobs row")
        # String-keyed capture -> logprobs via the engine-resolved label pieces.
        # A repeated decoded string inside one row would make the value lookup
        # ambiguous; the two known colliding strings ('', U+FE0F) are not label
        # pieces, and any other surprise collision fails closed here.
        if len(row) != len(set(row.keys())):
            raise CaptureIntegrityError("duplicate keys in capture row (dict impossible)")
        piece_lps = {}
        for tid in req.label_ids:
            piece = pieces.get(tid)
            if piece is None:
                raise CaptureIntegrityError(f"label id {tid} has no engine-resolved piece")
            if piece not in row:
                raise CaptureIntegrityError(
                    f"active label piece {piece!r} (id {tid}) missing from capture")
            piece_lps[tid] = row[piece]

        # Engine echo checks: the usage row must describe the submitted prompt.
        usage = resp.get("usage") or {}
        n_prompt = usage.get("prompt_tokens")
        if n_prompt is not None and n_prompt != len(req.prompt_ids):
            raise CaptureIntegrityError(
                f"engine usage.prompt_tokens={n_prompt} != prompt length {len(req.prompt_ids)}")
        completion_tokens = usage.get("completion_tokens")
        if completion_tokens is not None and completion_tokens != self.internal_generated_tokens:
            raise CaptureIntegrityError(
                f"engine generated {completion_tokens} tokens, expected "
                f"{self.internal_generated_tokens} (end-of-prompt invariant)")
        # Finiteness (gateway re-checks too; adapter refuses before returning).
        for tid, v in piece_lps.items():
            if (v != v) or v in (float("inf"), float("-inf")):
                raise CaptureIntegrityError(f"NaN/-inf in captured logprob for label id {tid}")

        # Diagnostic capture (wide lane full 256-label catalog), best effort:
        # diagnostic ids missing from the row are reported, never fatal.
        diagnostic_scores = []
        if req.diagnostic_label_ids:
            diag_map = {}
            try:
                dpieces = self._label_pieces(req.diagnostic_label_ids)
            except CaptureIntegrityError:
                dpieces = {}
            for tid in req.diagnostic_label_ids:
                piece = dpieces.get(tid)
                if piece is not None and piece in row:
                    diag_map[tid] = row[piece]
            diagnostic_scores = [diag_map[t] for t in req.diagnostic_label_ids if t in diag_map]
        diagnostic_complete = (len(diagnostic_scores) == len(req.diagnostic_label_ids)
                               if req.diagnostic_label_ids else None)

        backend_identity = {
            "engine_request_id": resp.get("id"),
            "created": resp.get("created"),
            "served_model": resp.get("model"),
            "service_tier": resp.get("service_tier"),
            "system_fingerprint": resp.get("system_fingerprint"),
            "finish_reason": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"),
            "n_capture_entries": len(row),
        }
        return ScoreResult(
            request_id=req.request_id,
            engine_request_id=engine_request_id,
            backend_identity=backend_identity,
            prompt_digest=req.prompt_digest,
            prompt_len=len(req.prompt_ids),
            terminal_position=req.terminal_position,
            label_ids=list(req.label_ids),
            scores=[piece_lps[t] for t in req.label_ids],
            score_type=self.score_type,
            diagnostic=dict(zip(req.diagnostic_label_ids, diagnostic_scores))
            if req.diagnostic_label_ids else {},
            diagnostic_complete=diagnostic_complete,
            revisions={
                "model_profile": self.profile.get("profile_id"),
                "weights_sha256": self.profile.get("weights", {}).get("sha256"),
                "tokenizer_sha256": self.profile.get("tokenizer_sha256"),
                "chat_template_sha256": self.profile.get("chat_template_sha256"),
                "engine": "vllm 0.34.1rc1.dev337 (stock, gateway-side capture, spark2)",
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
                "masking": "client-side (server allowed_token_ids is sampling-only)",
                "capture_token_keying": "decoded-piece strings via engine prompt_logprobs echo",
                "label_pieces_resolved": len(req.label_ids),
            },
        )


def _truncate_assistant_text_tail(ids):
    """End the scored surface at the last assistant text-block opener.

    The Inkling chat template appends <|end_message|> (200010) and
    <|content_model_end_sampling|> (200006) after the final assistant turn
    (and a space token 220 after the assistant content). The scored position
    is the next token after <|message_model|><|content_text|> (200001, 200004)
    — identical semantics to the W1 trailing-space strip, one token family
    different. Fails closed if the expected opener pair is absent.
    """
    ids = list(ids)
    last_open = -1
    for i in range(len(ids) - 1):
        if ids[i] == 200001 and ids[i + 1] == 200004:
            last_open = i + 1
    if last_open < 0:
        raise CaptureIntegrityError(
            "rendered ids contain no <|message_model|><|content_text|> assistant opener")
    return ids[:last_open + 1]


ADAPTERS = {
    "llamacpp": LlamaCppAdapter,
    "vllm": VllmAdapter,
}

# W4: the native hybrid score task lives in its own module (imports the
# engine_adapter types, so engine_adapter cannot import it back circularly)
def _native_adapter_cls():
    from hybrid_decision.native_adapter import LlamaCppNativeAdapter
    return LlamaCppNativeAdapter