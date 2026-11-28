import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

QDRANT_STORE_URL = os.getenv("QDRANT_STORE_URL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "qwen/qwen3-embedding-8b"
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS") or "2560")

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

# Per-preset overrides; empty means use LLM_PROVIDER and that provider's preset model
LLM_FAST_MODEL = os.getenv("LLM_FAST_MODEL") or ""
LLM_FAST_PROVIDER = os.getenv("LLM_FAST_PROVIDER") or ""
LLM_REASONING_MODEL = os.getenv("LLM_REASONING_MODEL") or ""
LLM_REASONING_PROVIDER = os.getenv("LLM_REASONING_PROVIDER") or ""
LLM_GENERATION_MODEL = os.getenv("LLM_GENERATION_MODEL") or ""
LLM_GENERATION_PROVIDER = os.getenv("LLM_GENERATION_PROVIDER") or ""
# judge grades relevance most reliably, fast and reasoning misjudged real retrievals
LLM_GRADER_PRESET = os.getenv("LLM_GRADER_PRESET") or "judge"
LLM_JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL") or ""
LLM_JUDGE_PROVIDER = os.getenv("LLM_JUDGE_PROVIDER") or ""
# ingest summaries can use their own provider, unset falls back to the fast preset
LLM_INGEST_MODEL = os.getenv("LLM_INGEST_MODEL") or ""
LLM_INGEST_PROVIDER = os.getenv("LLM_INGEST_PROVIDER") or ""
LLM_INGEST_TPM = int(os.getenv("LLM_INGEST_TPM") or "200000")
LLM_INGEST_CONCURRENCY = int(os.getenv("LLM_INGEST_CONCURRENCY") or "4")
LLM_GENERATION_CHOICES = [m.strip() for m in (os.getenv("LLM_GENERATION_CHOICES") or "").split(",") if m.strip()]

# LangSmith tracing
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag-ai-agent")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

# Neo4j (Graph RAG)
NEO4J_URI = os.getenv("NEO4J_URI", "") # empty for now
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4jpassword")

# 512 tokens is ~2k chars, short enough for minilm to read whole
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE") or "512")
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP") or "64")

# cross-encoder reranking: flashrank (cpu, onnx), mxbai (heavier) or off
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "flashrank")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "")
RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N") or "12")
# bounds reranker memory, 12 parallel 100-passage calls once hit 56 GB
RERANKER_BATCH = int(os.getenv("RERANKER_BATCH") or "16")
RERANKER_CONCURRENCY = int(os.getenv("RERANKER_CONCURRENCY") or "2")
# must exceed RERANKER_TOP_N or the reranker has nothing to choose from
VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES") or "60")
# flashrank caches to /tmp by default, which macos clears
RERANKER_CACHE_DIR = os.getenv(
    "RERANKER_CACHE_DIR", str(Path.home() / ".cache" / "flashrank")
)

# which summary trees to build: structural, raptor or both
HIERARCHY_MODE = os.getenv("HIERARCHY_MODE", "structural")
# where raptor takes its leaves from: hybrid (bm25 + dense) or dense
RAPTOR_LEAVES = (os.getenv("RAPTOR_LEAVES") or "hybrid").lower()
# keyword side of hybrid search: qdrant (persistent sparse index) or memory (rebuilt per query)
BM25_BACKEND = (os.getenv("BM25_BACKEND") or "qdrant").lower()
BM25_K1 = float(os.getenv("BM25_K1") or "1.5")
BM25_B = float(os.getenv("BM25_B") or "0.75")
# mean chunk length in tokens, stands in for corpus avgdl
BM25_AVG_LEN = float(os.getenv("BM25_AVG_LEN") or "220")
