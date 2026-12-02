"""Model profile loader for hybrid_decision (handoff §5 module 2).

Owns: profile/surface/catalog identity, frozen prompt surfaces, derived label
token ids. Never owns scheduler/transport state and never reads Qwen
(qfn-configs) token ids — those do not transfer (W1 report §7 item 6).
"""
import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROFILE_PATH = os.path.join(REPO, "profiles", "inkling2-mini", "profile.json")
SURFACE_PATH = os.path.join(REPO, "profiles", "inkling2-mini", "surface.json")
SPLASH_PATH = os.path.join(REPO, "profiles", "inkling2-mini", "splash.json")

SCHEMA = "inkling.profile/1"
SPLASH_SCHEMA = "inkling.splash/1"
PROFILE_ID = "inkling2-mini"
FROZEN_SURFACE = "inkling_answer_suffix-v1"
LETTERS = "ABCDEFGHIJKLMNOP"


class ProfileError(RuntimeError):
    """Profile/catalog integrity failure — fail closed before serving."""


def load_profile(path=PROFILE_PATH):
    with open(path) as f:
        p = json.load(f)
    validate_profile(p)
    return p


def load_surface(path=SURFACE_PATH):
    with open(path) as f:
        return json.load(f)


def validate_profile(p):
    """Fail-closed profile validation: every lane must resolve to token ids."""
    if p.get("schema") != SCHEMA or p.get("profile_id") != PROFILE_ID:
        raise ProfileError(f"unexpected profile schema/id: {p.get('schema')}/{p.get('profile_id')}")
    letters = p.get("letters_token_ids", {})
    if sorted(letters.keys()) != sorted(LETTERS) or len(set(letters.values())) != 16:
        raise ProfileError(f"letters catalog must have 16 unique A..P ids, got {len(letters)}")
    boolean = p.get("boolean_token_ids", {})
    if set(boolean.keys()) != {"false", "true"} or len(set(boolean.values())) != 2:
        raise ProfileError(f"boolean catalog must be exactly false/true, got {boolean}")
    wide = p.get("wide_label_token_ids", {})
    labels = p.get("wide_labels", [])
    if len(wide) != 256 or len(labels) != 256:
        raise ProfileError(f"wide catalog must have 256 labels+ids, got {len(wide)}/{len(labels)}")
    if sorted(labels) != sorted(wide.keys()):
        raise ProfileError("wide_labels and wide_label_token_ids keys disagree")
    if len(set(wide.values())) != 256:
        raise ProfileError("wide token ids are not unique")
    frozen = p.get("frozen_surface")
    if frozen != FROZEN_SURFACE or frozen not in p.get("surface_candidates", []):
        raise ProfileError(f"frozen surface must be {FROZEN_SURFACE}")
    # letters ids must equal the wide-catalog ids for A..P (same single tokens)
    for ch in LETTERS:
        if letters[ch] != wide[ch]:
            raise ProfileError(f"letters id for {ch} disagrees with wide catalog")
    return True


def catalog_digest(p):
    """Semantic digest of the derived catalog (QFN catalog_digest recipe)."""
    payload = {
        "letters_token_ids": p["letters_token_ids"],
        "boolean_token_ids": p["boolean_token_ids"],
        "labels": p["wide_labels"],
        "token_ids": [p["wide_label_token_ids"][l] for l in p["wide_labels"]],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def load_splash_profile(path=SPLASH_PATH, base=None):
    """W6 B3: load + fail-closed-validate the Splash capability map.

    Every field is validated against the B1 pin (docs/w6-splash-api-pin.md):
    schema/engine pin, score_type, option caps (2-16 judgments), endpoints,
    weight-pack checksum, engine-owned prompt control, confidence policy.
    When `base` (the loaded profile.json) is given, the weight checksum and
    the profile id must agree — a Splash extension describing a different
    model fails closed here, before any engine is contacted.
    """
    with open(path) as f:
        s = json.load(f)
    validate_splash_profile(s, base=base)
    return s


def validate_splash_profile(s, base=None):
    if not isinstance(s, dict):
        raise ProfileError("splash profile must be an object")
    if s.get("schema") != SPLASH_SCHEMA or s.get("profile_id") != PROFILE_ID:
        raise ProfileError(f"unexpected splash schema/id: {s.get('schema')}/{s.get('profile_id')}")
    if s.get("engine") != "splash":
        raise ProfileError(f"splash profile engine must be 'splash', got {s.get('engine')!r}")
    rev = s.get("engine_revision")
    if not isinstance(rev, str) or len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        raise ProfileError("engine_revision must be a pinned 40-hex commit sha")
    if not s.get("engine_version"):
        raise ProfileError("engine_version missing")
    if s.get("score_type") != "post_model_logits":
        raise ProfileError(f"splash score_type must be post_model_logits, got {s.get('score_type')!r}")
    caps = s.get("option_caps", {})
    j = caps.get("judgments", {})
    if j.get("min") != 2 or j.get("max") != 16:
        raise ProfileError(f"splash judgments cap must be 2-16 (B1 pin), got {j}")
    wire = caps.get("native_wire", {})
    if wire.get("client_reachable") is not False:
        raise ProfileError("native_wire must be marked not client_reachable (B1 pin)")
    if s.get("prompt_control", {}).get("engine_owned_prompt") is not True:
        raise ProfileError("splash prompt must be engine-owned (B1 pin: no prompt submission)")
    if s.get("prompt_control", {}).get("prompt_version") != "direct-options-v1":
        raise ProfileError("splash prompt_version must be direct-options-v1")
    if s.get("weights_unchanged") is not True or s.get("learned_head") is not False:
        raise ProfileError("splash package must be state-weights-only: weights_unchanged, no learned head")
    wp = s.get("weight_pack", {})
    sha = wp.get("sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ProfileError("weight_pack.sha256 must be a 64-hex checksum")
    if not s.get("confidence_policy", {}).get("gateway_owned"):
        raise ProfileError("confidence must be gateway-owned (engine concentration is a forbidden remap)")
    eps = s.get("endpoints", {})
    for k in ("judgments", "apply_template", "tokenize", "health"):
        if not isinstance(eps.get(k), str) or not eps[k].startswith("/"):
            raise ProfileError(f"endpoints.{k} missing or not an absolute path")
    if base is not None:
        if s.get("profile_id") != base.get("profile_id"):
            raise ProfileError("splash profile describes a different profile_id than the base profile")
        if wp.get("sha256") != base.get("weights", {}).get("sha256"):
            raise ProfileError("splash weight_pack checksum disagrees with the base profile weights")
    return True


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
