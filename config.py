import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

QDRANT_STORE_URL = os.getenv("QDRANT_STORE_URL")

RABBITMQ_URL = os.getenv("RABBITMQ_URL", "")
RABBITMQ_EXCHANGE = os.getenv("RABBITMQ_EXCHANGE", "")
RABBITMQ_ROUTING_KEY = os.getenv("RABBITMQ_ROUTING_KEY", "")
RABBITMQ_QUEUE = os.getenv("RABBITMQ_QUEUE", "")

GO_API_URL = os.getenv("GO_API_URL", "http://localhost:8080/api/v1/service")
GO_API_KEY = os.getenv("GO_API_KEY")

HF_TOKEN = os.getenv("HF_TOKEN")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

OPEN_ROUTER_API_KEY = os.getenv("OPEN_ROUTER_API_KEY", "")

# LLM provider: "groq", "cerebras", or "together"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")

# LangSmith tracing
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag-ai-agent")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

# Neo4j (Graph RAG)
NEO4J_URI = os.getenv("NEO4J_URI", "") # empty for now
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4jpassword")

# cross-encoder reranking: flashrank (cpu, onnx), mxbai (heavier) or off
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "flashrank")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "")
RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "6"))
VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES", "6"))
# flashrank caches to /tmp by default, which macos clears
RERANKER_CACHE_DIR = os.getenv(
    "RERANKER_CACHE_DIR", str(Path.home() / ".cache" / "flashrank")
)

HIERARCHY_MODE = os.getenv("HIERARCHY_MODE", "both")

EVAL_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "")
EVAL_JUDGE_API_BASE = os.getenv("EVAL_JUDGE_API_BASE", "https://openrouter.ai/api/v1")
EVAL_JUDGE_API_KEY = os.getenv("EVAL_JUDGE_API_KEY", "") or OPEN_ROUTER_API_KEY
