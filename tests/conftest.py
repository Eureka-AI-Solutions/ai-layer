import os

os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
os.environ.setdefault("OPEN_ROUTER_API_KEY", "test-key-not-used")
os.environ.setdefault("QDRANT_STORE_URL", "http://localhost:6333")

import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"
