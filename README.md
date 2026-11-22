# Eureka AI layer

Python worker for the Eureka RAG chatbot. Consumes document/chat events from
RabbitMQ, runs the agentic RAG pipeline (route -> retrieve -> corrective-RAG
grade -> generate), and streams answers + citations back to the Go API.

## Stack
- LlamaIndex + Qdrant (vector store; `user_docs`, `doc_hierarchy`, `doc_raptor`)
- FastAPI shell - hosts the RabbitMQ consumer in its lifespan; only `/health`,
  there is no RAG HTTP API
- Cross-encoder re-ranking (flashrank / mxbai / off)
- Two hierarchy indexes selectable via `HIERARCHY_MODE`: `structural`
  (markdown-heading tree) and `raptor` (clustered tree); `both` builds both

## Run
    python -m venv .venv && ./.venv/bin/pip install -r requirements.txt
    cp .env.tmpl .env          # then fill it in
    ./.venv/bin/python main.py

Needs Qdrant (:6333), RabbitMQ (:5672), and the Go API reachable at
`GO_API_URL`. `docker compose up` in `../api-layer` brings up the infra.

## Tests
    ./.venv/bin/python -m pytest -q

No network I/O - every model and client is faked.

