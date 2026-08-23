"""Centralized LLM provider with named presets over OpenAI-compatible backends."""

from llama_index.llms.openai_like import OpenAILike
import config

_PROVIDERS = {
    "groq": {
        "api_base": "https://api.groq.com/openai/v1",
        "api_key": config.GROQ_API_KEY,
        "models": {
            # qwen3-32b was decommissioned by Groq; qwen3.6-27b is the successor.
            "reasoning": "qwen/qwen3.6-27b",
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
            "fast": "llama3.1-8b",
            "generation": "gpt-oss-120b",
        },
    },
    "together": {
        "api_base": "https://api.together.xyz/v1",
        "api_key": config.TOGETHER_API_KEY,
        "models": {
            "reasoning": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "fast": "meta-llama/Llama-3.1-8B-Instruct-Turbo",
            "generation": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        },
    },
    "ollama": {
        "api_base": "http://localhost:11434/v1",
        "api_key": "ollama",
        "models": {
            "reasoning": "qwen2.5:14b",
            "fast": "llama3.1:8b",
            "generation": "qwen2.5:14b",
        },
    },
    "open_router": {
        "api_base": "https://openrouter.ai/api/v1",
        "api_key": config.OPEN_ROUTER_API_KEY,
        "models": {
            "reasoning": "stepfun/step-3.5-flash:free",
            "fast": "meta-llama/llama-3.1-8b-instruct",
            "generation": "qwen/qwen3.6-plus:free",
        },
    },
}

_TEMPERATURES = {
    "reasoning": 0.1,
    "fast": 0.1,
    "generation": 0.3,
}

# thinking models bill hidden reasoning against the budget, so reasoning needs headroom
_MAX_TOKENS = {
    "reasoning": 16384,
    "fast": 4096,
    "generation": 8192,
}

# effort per (preset, model), accepted values differ per model
_REASONING_EFFORT = {
    "fast": "low",
    "generation": "low",
}


def get_llm(preset: str = "fast") -> OpenAILike:
    """llm for a preset, model pins an openrouter model for this call only"""
    provider_name = config.LLM_PROVIDER
    provider = _PROVIDERS.get(provider_name, _PROVIDERS["open_router"])

    model = provider["models"].get(preset, provider["models"]["fast"])
    temperature = _TEMPERATURES.get(preset, 0.1)

    additional_kwargs = {}
    if model in provider.get("reasoning_models", ()):
        # Groq-specific fields, so they ride along in extra_body.
        extra_body: dict = {"reasoning_format": "hidden"}
        effort = _REASONING_EFFORT.get(preset)
        if effort:
            extra_body["reasoning_effort"] = effort
        additional_kwargs["extra_body"] = extra_body

    return OpenAILike(
        model=model,
        api_base=provider["api_base"],
        api_key=provider["api_key"],
        temperature=temperature,
        is_chat_model=True,
        max_tokens=_MAX_TOKENS.get(preset, 4096),
        additional_kwargs=additional_kwargs,
    )
