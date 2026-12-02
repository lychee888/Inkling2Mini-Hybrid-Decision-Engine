"""W7-B3 calibrator loading, key resolution, and application (scope §3.3-§3.4).

Owns: lazy loading of the versioned calibrator artifacts B2 fitted
(profiles/inkling2-mini/calibration/cal-v1-*.json), key resolution over the
(lane, option-count bucket, engine precision, template) tuple, and the pure
arithmetic application of a covering calibrator to a captured masked vector
(temperature scaling softmax(z/T) on the active label logits / vector-map gain
on p_max — no engine re-calls; handoff §508-511).

Fail-closed contract (scope §3.4 clause 4; G-W7-04):
  - a response is calibrated IFF a frozen calibrator's key COVERS the request's
    (lane, option-count bucket, engine precision, template) tuple AND the
    artifact is well-formed AND its recorded artifact sha256 matches the file
    bytes on disk. Every miss — missing artifact, key mismatch, hash mismatch,
    malformed fit — resolves to None and the gateway serves the legacy
    uncalibrated response. Never a partial or guessed calibration.
  - application is deterministic pure arithmetic on captured vectors: the same
    request resolves the same calibrator and yields the same calibrated output
    every time (scope §3.4 clause 6).

The issued-key register lives in logs/w7-calib-fit.json (B2's pre-declared
key-issuance criterion: assess-half ECE improves AND assess-half ECE <= lane
cap). cal-v1-letters-k2-iq4nl is deliberately NOT issued (assess ECE 0.344705
> 0.10 cap, n=24) — its artifact exists on disk but MUST NOT cover the k=2
letters lane; the resolution gate reads the register, not the artifact list
(fail-closed: a register-read failure disables calibration entirely).

noul decision point (scope §3.4 clause 5, R9): the fitted noul artifact
cal-v1-noul-k2-iq4nl.json exists and its key tuple covers the boolean bridge,
but promoting calibration into the noul response touches the W2 QFN
no-invented-field contract (noul carries p_true, no confidence field). Tier-1
default = noul responses UNCHANGED; the decision + the fitted artifact
reference are recorded here and in docs/w7-calibration.md and promotion is
deferred to the explicit chief decision (NOUL_PROMOTION_RATIFIED = False).
"""
import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAL_DIR = os.path.join(REPO, "profiles", "inkling2-mini", "calibration")
FIT_REPORT = os.path.join(REPO, "logs", "w7-calib-fit.json")

SCHEMA = "inkling.calibrator/1"
PROFILE_ID = "inkling2-mini"
CAL_SCHEMA = "w7.calib-fit/1"
FROZEN_SURFACE = "inkling_answer_suffix-v1"
CKPT = "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"
STOCK_KEY = {
    "checkpoint": CKPT,
    "template": FROZEN_SURFACE,
    "precision": "IQ4_NL",
}
# Fit-recorded capture engine per served adapter family (§3.3: the engine the
# fit consumed). Engine/precision transfer is measured, not assumed — the
# B2 transfer checks (logs/w7-calib-transfer-native.json: letters keys
# not-valid on :8892; logs/w7-calib-transfer-vllm.json: :8896 unreachable)
# validated the stock key ONLY on this engine family, so nothing else covers.
STOCK_ENGINE_BY_ADAPTER = {
    "llamacpp": "llamacpp-stock-capture",
}
# Precision a served adapter family presents to the key resolver (same
# measured-not-assumed rule: no adapter maps to a precision no key was fit on).
PRECISION_BY_ADAPTER = {
    "llamacpp": "IQ4_NL",
}
BRIER_CLIP_LO = 1e-12
BRIER_CLIP_HI = 1.0 - 1e-12

# noul decision point (scope §3.4 clause 5 / R9): noul promotion stays
# deferred to the chief decision; the W2 QFN no-invented-field contract stands.
NOUL_PROMOTION_RATIFIED = False
# The fitted noul artifact this decision defers (recorded per clause 5).
NOUL_DEFERRED_CALIBRATOR = "cal-v1-noul-k2-iq4nl"


class CalibrationError(RuntimeError):
    """A calibrator artifact or the issued-key register is malformed/unusable.

    Never escapes a resolve call — resolution is fail-closed to None; the
    registry keeps the reason for the audit record.
    """


def artifact_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ registry --
class CalibratorRegistry:
    """Lazy loader + resolver for the B2 calibrator artifacts (W4 pattern).

    Nothing is read at import or construction time; the first resolve() reads
    the issued-key register, then each artifact the first time its key is
    requested (lazy, one file per miss covered by exactly one read+validate).
    Every load validates the schema and the recorded artifact sha256 against
    the file bytes; any failure un-resolves that key permanently (fail closed)
    instead of serving an unverified fit.
    """

    def __init__(self, profile, cal_dir=None, fit_report=None):
        self.profile = profile
        self.cal_dir = cal_dir or CAL_DIR
        self.fit_report = fit_report or FIT_REPORT
        self._issued = None          # set of issued cal ids from the register
        self._register_read = False
        self._recorded_sha = {}      # cal_id -> artifact sha recorded by B2
        self._cache = {}             # cal_id -> parsed artifact (None = unusable)
        self._reason = {}            # cal_id -> fail-closed reason (audit trail)

    # ------------------------------------------------------------ register --
    def _load_register(self):
        """Read B2's key-issuance register (logs/w7-calib-fit.json).

        Fail-closed: unreadable/unexpected register -> issued set stays None
        and NOTHING calibrates until the register is repaired. Register
        entries missing from `keys` also disable calibration (a fit report
        that does not list the artifacts it shipped is not trustworthy).
        """
        self._register_read = True
        try:
            with open(self.fit_report) as f:
                rep = json.load(f)
            if rep.get("schema") != CAL_SCHEMA or rep.get("fit_seed") != 20261207:
                raise CalibrationError("unexpected fit-report schema/seed")
            keys = rep.get("keys")
            arts = rep.get("artifacts")
            if not isinstance(keys, dict) or not isinstance(arts, dict):
                raise CalibrationError("fit report lacks keys/artifacts maps")
            if set(keys) != set(arts):
                raise CalibrationError(
                    "fit report keys/artifacts disagree — refusing to trust it")
            for cid, a in arts.items():
                sha = a.get("sha256") if isinstance(a, dict) else None
                if not isinstance(sha, str) or len(sha) != 64 or \
                        any(c not in "0123456789abcdef" for c in sha):
                    raise CalibrationError(
                        f"register artifact sha for {cid} is not a 64-hex sha256")
                self._recorded_sha[cid] = sha
            self._issued = {cid for cid, k in keys.items() if k.get("issued") is True}
        except Exception as e:    # noqa: BLE001 — every failure is fail-closed
            self._issued = None
            self._reason["<register>"] = f"register unreadable/untrusted: {e}"

    def issued_calibrators(self):
        """Cal ids B2 actually issued (register read lazily, once)."""
        if not self._register_read:
            self._load_register()
        return set(self._issued or ())

    # ------------------------------------------------------------ artifact --
    def _load_artifact(self, cal_id):
        if cal_id in self._cache:
            return self._cache[cal_id]
        art = None
        path = os.path.join(self.cal_dir, f"{cal_id}.json")
        try:
            sha = artifact_sha256(path)
            with open(path) as f:
                art = json.load(f)
            validate_artifact(art, sha)
            # artifact-hash gate (§3.4 clause 4): the file bytes must match the
            # sha B2's register recorded for the issued key — a tampered or
            # replaced artifact fails closed
            if sha != self._recorded_sha.get(cal_id):
                raise CalibrationError(
                    f"artifact sha mismatch: file {sha[:16]}… != register "
                    f"{str(self._recorded_sha.get(cal_id))[:16]}…")
        except Exception as e:    # noqa: BLE001 — every failure is fail-closed
            art = None
            self._reason[cal_id] = f"artifact unusable: {e}"
        self._cache[cal_id] = art
        return art

    def fail_closed_reasons(self):
        """Fail-closed decisions recorded so far (audit trail; tests/readme)."""
        return dict(self._reason)


# ------------------------------------------------------------- key resolution --
def option_bucket(lane, n):
    """Option-count bucket per §3.3 edges (2 / 3-6 / 7-16 / k=6 score)."""
    if lane == "score":
        return "k6" if n == 6 else None
    if lane == "letters":
        if n == 2:
            return "k2"
        if 3 <= n <= 6:
            return "k3-6"
        if 7 <= n <= 16:
            return "k7-16"
    return None


def artifact_id(lane, bucket):
    return f"cal-v1-{lane}-{bucket}-iq4nl"


def lane_for_request(kind, n):
    """Key lane for a request kind/option count (letters buckets, or score).

    Only kind='score' maps to the score lane: the k=6 rubric discriminator
    (options exactly '0'..'5') is the gateway's score_kind() check — a plain
    6-way choice stays on the letters bucket (never extrapolate the score
    calibrator onto non-rubric keys).
    """
    if kind == "noul":
        return "noul", 2
    if kind == "score":
        return "score", n
    if kind == "choice":
        return "letters", n
    return None, n


def resolve(registry, kind, n, adapter_family, surface_id):
    """Resolve the covering calibrator for a request, or None (fail closed).

    Returns (cal_id, artifact, sha256) when a frozen, issued, well-formed
    calibrator whose key tuple covers (lane, option-count bucket, engine
    precision, template) exists; (None, None, None) on every miss.
    """
    try:
        lane, n_norm = lane_for_request(kind, n)
        if lane is None:
            return None, None, None
        bucket = option_bucket(lane, n_norm)
        if bucket is None:
            return None, None, None
        precision = PRECISION_BY_ADAPTER.get(adapter_family)
        if precision is None:
            return None, None, None
        if surface_id != FROZEN_SURFACE:
            return None, None, None     # template key component (§3.3)
        issued = registry.issued_calibrators()
        if issued is None:
            return None, None, None
        cal_id = artifact_id(lane, bucket)
        if cal_id not in issued:
            return None, None, None
        art = registry._load_artifact(cal_id)
        if art is None:
            return None, None, None
        key = art["key"]
        # full key-tuple match (checkpoint/template/precision/engine_family +
        # pinned option-count edges) — anything else is a fail-closed miss
        want = dict(STOCK_KEY)     # type: dict[str, object]
        want["engine_family"] = STOCK_ENGINE_BY_ADAPTER.get(adapter_family)
        want["lane"] = lane
        want["bucket"] = bucket
        want["option_count_range"] = (
            key["option_count_range"] if bucket == "k6" else
            {"k2": [2, 2], "k3-6": [3, 6], "k7-16": [7, 16]}[bucket])
        for k, v in want.items():
            if key.get(k) != v:
                return None, None, None
        return cal_id, art, artifact_sha256(os.path.join(registry.cal_dir,
                                                         f"{cal_id}.json"))
    except Exception as e:        # noqa: BLE001 — every miss is fail-closed
        registry._reason[f"<resolve:{kind}/{n}/{adapter_family}>"] = repr(e)
        return None, None, None


# ------------------------------------------------------------------- validation --
def validate_artifact(art, expected_sha=None):
    """Fail-closed artifact validation (shape + family params + hash).

    Any structural problem raises; resolve() catches and un-resolves the key.
    """
    if not isinstance(art, dict):
        raise CalibrationError("calibrator artifact must be an object")
    if art.get("schema") != SCHEMA:
        raise CalibrationError(f"unexpected calibrator schema {art.get('schema')!r}")
    cal_id = art.get("cal_id")
    if not isinstance(cal_id, str) or not cal_id.startswith("cal-v1-"):
        raise CalibrationError(f"bad cal_id {cal_id!r}")
    key = art.get("key")
    if not isinstance(key, dict):
        raise CalibrationError("calibrator artifact lacks a key tuple")
    for field in ("checkpoint", "template", "precision", "engine_family",
                  "lane", "bucket", "option_count_range"):
        if not key.get(field) and key.get(field) != []:
            raise CalibrationError(f"key tuple missing {field}")
    ocr = key["option_count_range"]
    if (not isinstance(ocr, list) or len(ocr) != 2 or
            any(not isinstance(x, int) for x in ocr) or ocr[0] > ocr[1]):
        raise CalibrationError(f"option_count_range not a pinned [lo, hi]: {ocr!r}")
    fam = art.get("family")
    params = art.get("params")
    if fam == "temp":
        t = params.get("T") if isinstance(params, dict) else None
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not t > 0:
            raise CalibrationError(f"temperature T not a positive number: {t!r}")
    elif fam == "vecmap":
        if not isinstance(params, dict):
            raise CalibrationError("vecmap params missing")
        kx, ky = params.get("knots_x"), params.get("knots_y")
        if (not isinstance(kx, list) or not isinstance(ky, list) or
                not kx or len(kx) != len(ky) or len(kx) < 2 or
                any(not isinstance(x, (int, float)) for x in kx + ky) or
                sorted(kx) != list(kx)):
            raise CalibrationError("vecmap knots malformed")
    else:
        raise CalibrationError(f"unknown calibrator family {fam!r}")
    validity = art.get("validity")
    if not isinstance(validity, dict):
        raise CalibrationError("calibrator artifact lacks a validity block")
    if validity.get("argmax_invariance", {}).get("passed") is not True:
        raise CalibrationError("artifact does not assert argmax invariance")
    if not isinstance(validity.get("not_valid_for"), list):
        raise CalibrationError("artifact lacks the not_valid_for list")
    prov = art.get("provenance")
    if not isinstance(prov, dict) or not prov.get("tool"):
        raise CalibrationError("artifact lacks provenance")
    return True


# ---------------------------------------------------------------- application --
def softmax_T(z, T):
    """Temperature-scaled masked softmax — exact port of the B2 fit operator."""
    m = max(z)
    e = [2.718281828459045 ** ((v - m) / T) for v in z]
    s = sum(e)
    if not (s > 0.0) or s != s or s == float("inf"):
        raise CalibrationError("temperature-scaled normalizer is not finite positive")
    return [x / s for x in e]


def apply_vecmap(probs, knots_x, knots_y):
    """Piecewise-linear gain on p_max + rank-1 residual — B2 fit operator."""
    if not probs:
        raise CalibrationError("empty probability vector")
    p_max = max(probs)
    idx = max(range(len(probs)), key=lambda j: probs[j])
    g = pwl(p_max, knots_x, knots_y)
    q = [p * g for p in probs]
    q[idx] += 1.0 - sum(q)
    q[idx] = min(max(q[idx], BRIER_CLIP_LO), BRIER_CLIP_HI)
    s = sum(q)
    if not (s > 0.0) or s != s or s == float("inf"):
        raise CalibrationError("vector-map normalizer is not finite positive")
    return [x / s for x in q]


def pwl(x, knots_x, knots_y):
    if x <= knots_x[0]:
        return knots_y[0]
    if x >= knots_x[-1]:
        return knots_y[-1]
    for i in range(1, len(knots_x)):
        if x <= knots_x[i]:
            x0, x1, y0, y1 = knots_x[i - 1], knots_x[i], knots_y[i - 1], knots_y[i]
            if x1 == x0:
                return y1
            return y0 + (x - x0) / (x1 - x0) * (y1 - y0)
    return knots_y[-1]


def apply_calibrator(art, scores):
    """Apply a validated calibrator to captured label scores — pure arithmetic.

    scores: the adapter's captured label scores for the active labels, in
    option order. Both artifact families consume the masked log-softmax values
    the gateway already captured (raw log-softmax == logits up to the shared
    additive constant, which cancels inside the softmax) — no engine re-calls,
    no re-rank (temperature/vector-map maps are monotone in p).

    Returns the calibrated probability vector (same order/length), or raises
    CalibrationError — the caller fails closed to uncalibrated.
    """
    if not scores:
        raise CalibrationError("no captured scores to calibrate")
    z = list(scores)
    fam = art["family"]
    params = art["params"]
    if fam == "temp":
        probs = softmax_T(z, params["T"])
    else:
        probs = apply_vecmap(softmax_T(z, 1.0), params["knots_x"], params["knots_y"])
    s = sum(probs)
    if abs(s - 1.0) > 1e-9:
        raise CalibrationError(f"calibrated vector sums to {s!r}, expected 1.0")
    if any((p != p) or p == float("inf") or p < 0.0 for p in probs):
        raise CalibrationError("calibrated vector has a non-finite/negative entry")
    return probs


def provenance_block(cal_id, art, artifact_sha, key_values=None):
    """calibrator provenance block for a calibrated response (§3.4 clause 3)."""
    return {
        "id": cal_id,
        "key": key_values if key_values is not None else {
            k: art["key"][k] for k in
            ("checkpoint", "template", "precision", "engine_family",
             "lane", "bucket", "option_count_range")},
        "artifact_sha256": artifact_sha,
        "fit_seed": art.get("fit_seed"),
        "assess_half_ece_after": art.get("validity", {}).get("assess_half_ece_after"),
    }


__all__ = [
    "CalibrationError", "CalibratorRegistry", "artifact_sha256", "resolve",
    "apply_calibrator", "provenance_block", "option_bucket", "artifact_id",
    "lane_for_request", "softmax_T", "apply_vecmap", "validate_artifact",
    "NOUL_PROMOTION_RATIFIED", "NOUL_DEFERRED_CALIBRATOR",
]
