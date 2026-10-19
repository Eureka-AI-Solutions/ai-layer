from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

Rate = tuple[float, float]

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
LIVE_TTL_SECONDS = 6 * 3600
FETCH_TIMEOUT_SECONDS = 5.0

# groq and other direct providers have no pricing api, so rates live here
_STATIC: dict[str, Rate] = {
    "openai/gpt-oss-20b":   (0.10, 0.50),
    "openai/gpt-oss-120b":  (0.15, 0.75),
    "qwen/qwen3.6-27b":     (0.60, 3.00),
    "qwen/qwen3-embedding-8b": (0.01, 0.0),
    "anthropic/claude-haiku-5.5":  (0.10, 0.50),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "openai/gpt-5":                (1.25, 10.00),
    "google/gemini-2.5-flash":     (0.30, 2.50),
    "qwen/qwen3.6-plus":           (0.33, 1.95),
    "stepfun/step-3.5-flash":      (0.10, 0.30),
    "meta-llama/llama-3.1-8b-instruct": (0.05, 0.08),
}

_live: dict[str, Rate] = {}
_live_fetched_at: float = 0.0
_live_error: str = ""


def _load_static() -> dict[str, Rate]:
    path = os.getenv("EUREKA_PRICING")
    if not path:
        return dict(_STATIC)
    try:
        blob = json.loads(Path(path).read_text())
        return {k: (float(v[0]), float(v[1])) for k, v in blob.items()}
    except Exception as e:
        print(f"[Pricing] could not read EUREKA_PRICING={path!r}: {e}; using built-in table")
        return dict(_STATIC)


STATIC: dict[str, Rate] = _load_static()


def parse_openrouter(payload: dict) -> dict[str, Rate]:
    out: dict[str, Rate] = {}
    for model in payload.get("data", []):
        pricing = model.get("pricing") or {}
        try:
            prompt = float(pricing.get("prompt") or 0) * 1_000_000
            completion = float(pricing.get("completion") or 0) * 1_000_000
        except (TypeError, ValueError):
            continue
        if model.get("id"):
            out[model["id"]] = (prompt, completion)
    return out


def refresh_live(url: str = OPENROUTER_MODELS_URL, timeout: float = FETCH_TIMEOUT_SECONDS) -> bool:
    global _live, _live_fetched_at, _live_error
    if os.getenv("EUREKA_PRICING_LIVE", "1").lower() in ("0", "false", "no"):
        _live_error = "disabled by EUREKA_PRICING_LIVE"
        return False
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            parsed = parse_openrouter(json.loads(resp.read().decode("utf-8")))
    except Exception as e:
        _live_error = f"{type(e).__name__}: {e}"
        print(f"[Pricing] live price fetch failed ({_live_error}); using the static table")
        return False
    if not parsed:
        _live_error = "empty model list"
        return False
    _live, _live_fetched_at, _live_error = parsed, time.time(), ""
    print(f"[Pricing] {len(parsed)} OpenRouter prices loaded")
    return True


def live_is_fresh() -> bool:
    return bool(_live) and (time.time() - _live_fetched_at) < LIVE_TTL_SECONDS


def rate_for(model: str, provider: str = "") -> tuple[Rate | None, str]:
    if provider == "open_router" and model in _live:
        return _live[model], "live"
    if model in STATIC:
        return STATIC[model], "table"
    if model in _live:
        return _live[model], "live"
    return None, ""


def describe() -> str:
    if _live:
        age_h = (time.time() - _live_fetched_at) / 3600
        return f"OpenRouter live prices ({len(_live)} models, fetched {age_h:.1f} h ago) + static table for direct providers"
    return "static table only" + (f" (live fetch: {_live_error})" if _live_error else "")
