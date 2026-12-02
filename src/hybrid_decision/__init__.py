"""hybrid_decision — backend-neutral typed-decision gateway (W2, handoff §5).

Module split (governed by docs/handoff-20261127-implementation.md §5):
  gateway        endpoints, validation, lanes, softmax, confidence, identity checks
  profile        frozen Inkling-2-Mini profile/catalog/surface (derived, not Qwen)
  engine_adapter ScoreRequest/ScoreResult interface + llama.cpp capture adapter
  systemone      /v1/systemone Jev-shaped multi-question endpoint
  service        stdlib http.server entrypoint (python3 -m src.hybrid_decision.service)

The Qwen compatibility profile is intentionally NOT retained here: QFN token ids
and surfaces do not transfer (handoff §5, W1 report §7 item 6). Compatibility
means the public API contract, not the Qwen weights/tokenizer.
"""
__version__ = "0.1.0"
