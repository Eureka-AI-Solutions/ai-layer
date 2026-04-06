import os
from dotenv import load_dotenv

load_dotenv()

PSQL_DATABASE_URL = os.getenv("PSQL_DATABASE_URL")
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