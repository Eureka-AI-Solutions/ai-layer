"""Centralized LLM provider with named presets over OpenAI-compatible backends."""

from contextlib import contextmanager
from contextvars import ContextVar

from llama_index.core.callbacks import CallbackManager, CBEventType, EventPayload, TokenCountingHandler
from llama_index.llms.openai_like import OpenAILike
import config

# One token handler per preset, so spend is attributed to the stage that incurred it.
_TOKEN_HANDLERS: dict[str, TokenCountingHandler] = {}
_PRESET_MODELS: dict[str, str] = {}
_PRESET_PROVIDERS: dict[str, str] = {}


# handlers are process-wide, a contextvar keeps each chat's tokens apart
_SINK: ContextVar[list | None] = ContextVar("token_sink", default=None)


@contextmanager
def token_sink():
    """Collects (preset, model, prompt_tokens, completion_tokens, provider, billed_usd) per call."""
    calls: list[tuple] = []
    token = _SINK.set(calls)
    try:
        yield calls
    finally:
        _SINK.reset(token)


def billed_cost(payload: dict | None) -> float | None:
    if not payload:
        return None
    response = payload.get(EventPayload.RESPONSE) or payload.get(EventPayload.COMPLETION)
    raw = getattr(response, "raw", None)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raw = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw or {})
    usage = raw.get("usage") or {}
    if not isinstance(usage, dict):
        usage = usage.model_dump() if hasattr(usage, "model_dump") else {}
    cost = usage.get("cost")
    try:
        return float(cost) if cost is not None else None
    except (TypeError, ValueError):
        return None


class _PresetTokenHandler(TokenCountingHandler):
    def __init__(self, preset: str, model: str = "", provider: str = ""):
        super().__init__(verbose=False)
        self.preset = preset
        self.model = model
        self.provider = provider

    def on_event_end(self, event_type, payload=None, event_id="", **kwargs):
        super().on_event_end(event_type, payload=payload, event_id=event_id, **kwargs)
        sink = _SINK.get()
        if sink is None or event_type != CBEventType.LLM or payload is None or not self.llm_token_counts:
            return
        event = self.llm_token_counts.pop()
        sink.append((
            self.preset,
            self.model or _PRESET_MODELS.get(self.preset, self.preset),
            int(event.prompt_token_count or 0),
            int(event.completion_token_count or 0),
            self.provider or _PRESET_PROVIDERS.get(self.preset, ""),
            billed_cost(payload),
        ))


def _handler_for(preset: str, model: str = "", provider: str = "") -> TokenCountingHandler:
    key = f"{preset}:{model}" if model else preset
    if key not in _TOKEN_HANDLERS:
        _TOKEN_HANDLERS[key] = _PresetTokenHandler(preset, model, provider)
    return _TOKEN_HANDLERS[key]


def reset_token_handlers() -> None:
    """Clear counts so the next query starts from zero."""
    for handler in _TOKEN_HANDLERS.values():
        handler.reset_counts()


def drain_token_events() -> list[tuple]:
    """(preset, model, prompt_tokens, completion_tokens) per call since the last reset, then clear"""
    drained: list[tuple] = []
    for handler in _TOKEN_HANDLERS.values():
        preset = handler.preset
        model = handler.model or _PRESET_MODELS.get(preset, preset)
        provider = handler.provider or _PRESET_PROVIDERS.get(preset, "")
        for event in handler.llm_token_counts:
            drained.append((
                preset,
                model,
                int(event.prompt_token_count or 0),
                int(event.completion_token_count or 0),
                provider,
                None,
            ))
        handler.reset_counts()
    return drained

_PROVIDERS = {
    "groq": {
        "api_base": "https://api.groq.com/openai/v1",
        "api_key": config.GROQ_API_KEY,
        "models": {
            # qwen3-32b was decommissioned by Groq; qwen3.6-27b is the successor.
            "reasoning": "qwen/qwen3.6-27b",
            "judge": "qwen/qwen3.6-27b",  # same model, cheaper eval settings; see _REASONING_EFFORT
            "fast": "openai/gpt-oss-20b",
            "generation": "openai/gpt-oss-120b",
        },
        # reasoning models bill thinking against max_tokens, so hide it and cap effort
        "reasoning_models": {
            "qwen/qwen3.6-27b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        },
    },
    "cerebras": {
        "api_base": "https://api.cerebras.ai/v1",
        "api_key": config.CEREBRAS_API_KEY,
        "models": {
            "reasoning": "llama3.1-8b",
            "judge": "llama3.1-8b",  # same model, cheaper eval settings; see _REASONING_EFFORT
            "fast": "llama3.1-8b",
            "generation": "gpt-oss-120b",
        },
    },
    "together": {
        "api_base": "https://api.together.xyz/v1",
        "api_key": config.TOGETHER_API_KEY,
        "models": {
            "reasoning": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "judge": "meta-llama/Llama-3.3-70B-Instruct-Turbo",  # same model, cheaper eval settings; see _REASONING_EFFORT
            "fast": "meta-llama/Llama-3.1-8B-Instruct-Turbo",
            "generation": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        },
    },
    "ollama": {
        "api_base": "http://localhost:11434/v1",
        "api_key": "ollama",
        "models": {
            "reasoning": "qwen2.5:14b",
            "judge": "qwen2.5:14b",  # same model, cheaper eval settings; see _REASONING_EFFORT
            "fast": "llama3.1:8b",
            "generation": "qwen2.5:14b",
        },
    },
    "open_router": {
        "api_base": "https://openrouter.ai/api/v1",
        "api_key": config.OPEN_ROUTER_API_KEY,
        "models": {
            "reasoning": "stepfun/step-3.5-flash",
            "judge": "stepfun/step-3.5-flash",  # same model, cheaper eval settings; see _REASONING_EFFORT
            "fast": "meta-llama/llama-3.1-8b-instruct",
            "generation": "anthropic/claude-haiku-5.5",
        },
    },
}

_TEMPERATURES = {
    "reasoning": 0.1,
    "fast": 0.1,
    "generation": 0.3,
    "judge": 0.0,
    "ingest": 0.1,  # section and cluster summaries during indexing
}

# thinking models bill hidden reasoning against the budget, so reasoning needs headroom
_MAX_TOKENS = {
    "reasoning": 16384,
    "fast": 4096,
    "generation": 8192,
    "judge": 2048,
}

# effort per (preset, model), accepted values differ per model
_REASONING_EFFORT = {
    ("fast", "openai/gpt-oss-20b"): "low",
    ("ingest", "openai/gpt-oss-20b"): "low",
    # `generation` and `reasoning` keep the default; `judge` is a short verdict run hundreds of times.
    ("judge", "qwen/qwen3.6-27b"): "none",
}


def provider_name_for(preset: str) -> str:
    name = getattr(config, f"LLM_{preset.upper()}_PROVIDER", "") or (provider_name_for("fast") if preset == "ingest" else config.LLM_PROVIDER)
    return name if name in _PROVIDERS else "open_router"


def _resolve(preset: str) -> tuple[dict, str]:
    provider = _PROVIDERS[provider_name_for(preset)]
    model = getattr(config, f"LLM_{preset.upper()}_MODEL", "") or provider["models"].get(
        preset, (model_for("fast") if preset == "ingest" and provider_name_for("fast") == provider_name_for(preset) else provider["models"]["fast"])
    )
    return provider, model


def model_for(preset: str) -> str:
    return _resolve(preset)[1]


def get_llm(preset: str = "fast", model: str = "") -> OpenAILike:
    """llm for a preset, model pins an openrouter model for this call only"""
    pinned = bool(model)
    if pinned:
        provider_name = "open_router"
        provider = _PROVIDERS[provider_name]
    else:
        provider_name = provider_name_for(preset)
        provider, model = _resolve(preset)
    temperature = _TEMPERATURES.get(preset, 0.1)

    additional_kwargs = {}
    if model in provider.get("reasoning_models", ()):
        # Groq-specific fields, so they ride along in extra_body.
        extra_body: dict = {"reasoning_format": "hidden"}
        effort = _REASONING_EFFORT.get((preset, model))
        if effort:
            extra_body["reasoning_effort"] = effort
        additional_kwargs["extra_body"] = extra_body

    if not pinned:
        _PRESET_MODELS[preset] = model
        _PRESET_PROVIDERS[preset] = provider_name

    return OpenAILike(
        model=model,
        api_base=provider["api_base"],
        api_key=provider["api_key"],
        temperature=temperature,
        is_chat_model=True,
        max_tokens=_MAX_TOKENS.get(preset, 4096),
        additional_kwargs=additional_kwargs,
        callback_manager=CallbackManager([_handler_for(preset, model if pinned else "", provider_name if pinned else "")]),
    )
