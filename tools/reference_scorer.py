#!/usr/bin/env python3
"""W1 surface compiler + reference scorer, gateway-side capture on stock llama-server.

Contract (per docs/handoff-20261127-implementation.md W1):
  - Canonical prompt token ids reach the scorer: /tokenize (add_special=false,
    parse_special=true) renders special strings as single ids; token-array
    /completion prompts pass through untouched (no BOS: GGUF add_bos=false).
  - Capture: /completion with n_probs=n_vocab returns pre-sampling softmax over the
    full vocab at the generated position == end-of-prompt logits (raw log-softmax).
    Mask client-side over label ids -> masked softmax -> option keys.
  - No logit_bias, no grammar before capture. Sampling is irrelevant: n_predict=1,
    temperature=0, the single internal token is discarded (typed_output_tokens=0).
  - Label catalogs are DERIVED from the target tokenizer (logs/boundary-probe.json),
    never the Qwen catalog ids.

Surfaces (handoff §3.3/§6 candidates):
  letters-v1  : [kind] [state] [question] [options] A..P lines + assistant prefix
  wide-v1     : same block + assistant prefix, scored over the 256-label catalog

Usage:
  python3 reference_scorer.py score   --surface letters-v1 --k 8  [--port 8891]
  python3 reference_scorer.py devset  --surface letters-v1 --surface wide-v1 [--out logs/...]
  python3 reference_scorer.py selftest
"""
import argparse
import json
import math
import os
import time
import urllib.request
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
N_VOCAB_PADDED = 201024  # inkling2_loop.vocab_size (GGUF); returned top_logprobs cover the 200058 unpadded entries
N_VOCAB_UNPADDED = 200058


def post(base, path, payload, timeout=300):
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ---------------------------------------------------------------- profile ----
def load_profile():
    p = os.path.join(REPO, "profiles", "inkling2-mini", "profile.json")
    with open(p) as f:
        return json.load(f)


# --------------------------------------------------------------- surface ----
def render_letters_block(state, question, options):
    """Frozen letters surface body (per handoff §15 / qfn bare-v1 wire shape)."""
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


def surface_prompt(surface_id, state, question, options):
    """Return (messages, mode) for /apply-template rendering of a typed surface."""
    block = render_letters_block(state, question, options)
    if surface_id == "inkling_letters_prefix-v1":
        # handoff candidate (a): scored position is next token inside an assistant text block
        messages = [
            {"role": "user", "content": block},
            {"role": "assistant", "content": " "},  # nonempty so continuation is emitted
        ]
        mode = {"add_generation_prompt": False, "continue_final_message": "content"}
    elif surface_id == "inkling_answer_suffix-v1":
        # handoff candidate (b): question block ends with 'Answer:' inside the user turn
        messages = [
            {"role": "user", "content": block + "\nAnswer:"},
            {"role": "assistant", "content": " "},
        ]
        mode = {"add_generation_prompt": False, "continue_final_message": "content"}
    else:
        raise ValueError(f"unknown surface {surface_id}")
    return messages, mode


def render_canonical_ids(base, messages, mode, chat_template_kwargs=None):
    """Render via the engine's own template, then tokenize with parse_special.

    Returns the canonical token id list; rendered text never passes through a
    second chat-template pass.
    """
    body = dict(messages=messages, **mode)
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs
    rendered = post(base, "/apply-template", body)["prompt"]
    ids = post(base, "/tokenize", {"content": rendered, "add_special": False,
                                   "parse_special": True})["tokens"]
    return ids, rendered


def strip_trailing_space_ids(base, ids):
    """Drop the template's assistant-continuation space token, if present.

    The template continuation ' ' tokenizes to id 220 directly after
    <|content_text|>; the scored surface must end exactly at <|content_text|>
    (handoff §3.2: a trailing space retokenizes the wide labels).
    """
    if ids[-1] == 220:
        ids = ids[:-1]
    return ids


# ---------------------------------------------------------------- capture ----
def capture_full_vocab(base, prompt_ids):
    """End-of-prompt log-softmax over the full vocab (stock llama-server path).

    POST /completion with a token-array prompt; n_probs=n_vocab. The response's
    first (and only) completion_probabilities entry is the distribution at the
    end-of-prompt position (pre-sampling, post-softcap). The single generated
    token is scheduled (contract parity with QFN) and discarded.
    """
    r = post(base, "/completion", {
        "prompt": prompt_ids,
        "n_probs": N_VOCAB_PADDED,
        "n_predict": 1,
        "temperature": 0.0,
        "cache_prompt": False,
    })
    probs = r["completion_probabilities"][0]["top_logprobs"]
    ids = [e["id"] for e in probs]
    lps = [e["logprob"] for e in probs]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate token ids in capture")
    if any((x == float("-inf")) or (x != x) for x in lps):
        raise RuntimeError("NaN/-inf in captured logprobs")
    return {t: lp for t, lp in zip(ids, lps)}, {
        "n_capture": len(ids),
        "tokens_evaluated": r.get("tokens_evaluated"),
        "n_prompt_tokens": r.get("n_prompt_tokens"),
        "timings_prompt_ms": r.get("timings", {}).get("prompt_ms"),
    }


def masked_softmax(full_lps, label_ids):
    """Stable masked softmax over the active label ids (float64 accumulation).

    Raw logprobs are log-softmax values over the full vocab; the missing
    normalizer cancels, so max-subtraction softmax over the selected entries is
    exact. Missing or non-finite label values fail the request (no
    probabilities returned) per the capture-integrity rules.
    """
    missing = [t for t in label_ids if t not in full_lps]
    if missing:
        raise RuntimeError(f"label ids missing from capture: {missing[:8]}")
    vals = [full_lps[t] for t in label_ids]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    return [e / z for e in exps]


def legacy_confidence(p_max, n):
    """QFN /v1/systemone choice formula (compatibility statistic, not calibration)."""
    return (p_max - 1.0 / n) / (1.0 - 1.0 / n)


# ----------------------------------------------------------------- scorer ----
def score_options(base, surface_id, state, question, options, profile, want_all=False):
    """Score one typed choice. Returns typed result dict (qfn.decide-shaped)."""
    n = len(options)
    if not (2 <= n <= 256):
        raise ValueError(f"n_options={n} outside 2..256")
    if n <= 16:
        lane = "letters"
        label_ids = [profile["letters_token_ids"][chr(ord("A") + i)] for i in range(n)]
    else:
        lane = "wide"
        # handoff §3.2: only the prefix WITHOUT trailing space keeps all 256
        # labels single-token; the wide lane always uses the no-space prefix.
        label_ids = [profile["wide_label_token_ids"][l] for l in
                     profile["wide_labels"][:n]]

    messages, mode = surface_prompt(surface_id, state, question, options)
    ids, rendered = render_canonical_ids(base, messages, mode,
                                         profile["chat_template_kwargs"])
    ids = strip_trailing_space_ids(base, ids)

    t0 = time.time()
    full_lps, cap = capture_full_vocab(base, ids)
    capture_ms = (time.time() - t0) * 1000

    ps = masked_softmax(full_lps, label_ids)
    p_max = max(ps)
    idx = ps.index(p_max)  # ties keep the FIRST active option
    selected = options[idx]["key"] if isinstance(options[idx], dict) else options[idx]
    label = (chr(ord("A") + idx)) if lane == "letters" else profile["wide_labels"][idx]
    res = {
        "probabilities": {(o["key"] if isinstance(o, dict) else o): p
                          for o, p in zip(options, ps)},
        "selected": selected,
        "selected_label": label,
        "raw_max_probability": p_max,
        "confidence": legacy_confidence(p_max, n) if n > 1 else 0.0,
        "lane": lane,
        "n_options": n,
        "surface": surface_id,
        "capture": {
            "prompt_token_sha256": hashlib.sha256(
                json.dumps(ids).encode()).hexdigest()[:32],
            "n_prompt_tokens": len(ids),
            "capture_n": cap["n_capture"],
            "capture_ms": round(capture_ms, 1),
            "score_type": "raw_logprobs",  # never relabel as raw logits
        },
    }
    if want_all:
        res["_full_lps"] = full_lps
    return res


# ------------------------------------------------------------------ eval ----
def run_devset(base, surface_ids, profile, limit=None):
    rows = []
    path = os.path.join(REPO, "devset", "dev-v1.jsonl")
    cases = [json.loads(l) for l in open(path)]
    if limit:
        cases = cases[:limit]
    for c in cases:
        for sid in surface_ids:
            t0 = time.time()
            try:
                r = score_options(base, sid, c["state"], c["question"],
                                  c["options"], profile)
                correct = (r["selected"] == c["expected"])
                rows.append({"id": c["id"], "stratum": c["stratum"],
                             "n": len(c["options"]), "surface": sid,
                             "correct": bool(correct),
                             "p_max": round(r["raw_max_probability"], 4),
                             "latency_ms": round((time.time() - t0) * 1000, 1),
                             "expected": c["expected"], "selected": r["selected"]})
            except Exception as e:
                rows.append({"id": c["id"], "stratum": c["stratum"],
                             "n": len(c["options"]), "surface": sid,
                             "error": repr(e)[:200],
                             "latency_ms": round((time.time() - t0) * 1000, 1)})
    return rows


def summarize(rows):
    out = {}
    for sid in sorted({r.get("surface") for r in rows}):
        sub = [r for r in rows if r.get("surface") == sid and "error" not in r]
        errs = [r for r in rows if r.get("surface") == sid and "error" in r]
        acc = {}
        for st in sorted({r["stratum"] for r in sub}):
            s = [r for r in sub if r["stratum"] == st]
            acc[st] = round(sum(r["correct"] for r in s) / len(s), 4) if s else None
        acc["ALL"] = round(sum(r["correct"] for r in sub) / len(sub), 4) if sub else None
        out[sid] = {"n_ok": len(sub), "n_err": len(errs),
                    "accuracy_by_stratum": acc,
                    "mean_p_max": round(sum(r["p_max"] for r in sub) / len(sub), 4) if sub else None}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "devset", "selftest"])
    ap.add_argument("--base", default="http://localhost:8891")
    ap.add_argument("--surface", action="append", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    PROFILE = load_profile()
    base = args.base

    if args.cmd == "score":
        opts = [{"key": f"opt{i}", "description": f"Option number {i}"} for i in range(args.k)]
        r = score_options(base, args.surface[0], "The service is responding normally after a restart.",
                          "Which action fits the current state?",
                          [{"key": "observe", "description": "Continue observation"},
                           {"key": "restart", "description": "Restart the service again"}] if args.k == 2 else opts,
                          PROFILE, want_all=False)
        r.pop("_full_lps", None)
        print(json.dumps(r, indent=2, ensure_ascii=False))
    elif args.cmd == "selftest":
        smoke = {
            "state": "The web server returned HTTP 500 for all requests for the past 5 minutes. Restarting it fixed a similar incident last week.",
            "question": "Which action fits the current state?",
            "options": [{"key": "observe", "description": "Continue observation"},
                        {"key": "restart", "description": "Restart the service again"}],
            "expected": "restart",
        }
        for sid in ("inkling_letters_prefix-v1", "inkling_answer_suffix-v1"):
            r = score_options(base, sid, smoke["state"], smoke["question"], smoke["options"], PROFILE)
            print(f"{sid}: selected={r['selected']} p={r['probabilities']} conf={r['confidence']:.3f}")
    else:  # devset
        sids = args.surface or ["inkling_letters_prefix-v1", "inkling_answer_suffix-v1"]
        rows = run_devset(base, sids, PROFILE, args.limit)
        summary = summarize(rows)
        blob = {"base": base, "surfaces": sids, "summary": summary, "rows": rows}
        print(json.dumps(summary, indent=2))
        if args.out:
            with open(args.out, "w") as f:
                json.dump(blob, f, indent=1, ensure_ascii=False)
            print("wrote", args.out)
