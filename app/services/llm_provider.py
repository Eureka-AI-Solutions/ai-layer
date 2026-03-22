"""Centralized LLM provider with named presets."""

from llama_index.llms.openai_like import OpenAILike
import config

# Provider configs: base_url, api_key_env, and model names per preset
_PROVIDERS = {
    "groq": {
        "api_base": "https://api.groq.com/openai/v1",
        "api_key": config.GROQ_API_KEY,
        "models": {
            "reasoning": "llama-3.3-70b-versatile",
            "fast": "llama-3.1-8b-instant",
            "generation": "llama-3.3-70b-versatile",
        },
    },
    "cerebras": {
        "api_base": "https://api.cerebras.ai/v1",
        "api_key": config.CEREBRAS_API_KEY,
        "models": {
            "reasoning": "llama3.1-8b",
            "fast": "llama3.1-8b",
            "generation": "llama3.1-8b",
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
}

_TEMPERATURES = {
    "reasoning": 0.1,
    "fast": 0.1,
    "generation": 0.3,
}


def get_llm(preset: str = "fast") -> OpenAILike:
    provider_name = config.LLM_PROVIDER
    provider = _PROVIDERS.get(provider_name, _PROVIDERS["groq"])

    model = provider["models"].get(preset, provider["models"]["fast"])
    temperature = _TEMPERATURES.get(preset, 0.1)

    return OpenAILike(
        model=model,
        api_base=provider["api_base"],
        api_key=provider["api_key"],
        temperature=temperature,
        is_chat_model=True,
        max_tokens=4096,
    )
