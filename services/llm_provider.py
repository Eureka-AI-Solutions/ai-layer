"""Centralized LLM provider with named presets over OpenAI-compatible backends."""

from llama_index.llms.openai_like import OpenAILike
from llama_index.llms.google_genai import GoogleGenAI
import config

_PROVIDERS = {
    "groq": {
        "api_base": "https://api.groq.com/openai/v1",
        "api_key": config.GROQ_API_KEY,
        "models": {
            "router": "openai/gpt-oss-20b",
            "reasoning": "qwen/qwen3-32b",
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
    }
}

_TEMPERATURES = {
    "reasoning": 0.1,
    "fast": 0.1,
    "generation": 0.3,
}


def get_llm(preset: str = "fast"):
    """llm for a preset, model pins an openrouter model for this call only"""
    provider_name = config.LLM_PROVIDER
    provider = _PROVIDERS.get(provider_name, _PROVIDERS["open_router"])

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