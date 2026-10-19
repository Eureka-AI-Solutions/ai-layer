"""
FastAPI application entry point for the AI Chat Service.
"""
import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

import config
from services import pricing

# LangSmith tracing
if config.LANGSMITH_TRACING and config.LANGSMITH_API_KEY:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", config.LANGSMITH_API_KEY)
    os.environ.setdefault("LANGCHAIN_PROJECT", config.LANGSMITH_PROJECT)
    print(f"[LangSmith] Tracing enabled - project '{config.LANGSMITH_PROJECT}'")
else:
    print("[LangSmith] Tracing disabled (set LANGSMITH_API_KEY + LANGSMITH_TRACING=true to enable)")

from services.tracing import setup_tracing
setup_tracing()

from handlers.chat_message_handler import ChatMessageHandler
from handlers.dispatcher import EventDispatcher
from handlers.document_handler import DocumentHandler
from handlers.quiz_handler import QuizHandler
from consumer import MessageConsumer


async def refresh_prices_forever() -> None:
    """Keep OpenRouter prices fresh; a failed fetch leaves the static table in use."""
    while True:
        await asyncio.to_thread(pricing.refresh_live)
        await asyncio.sleep(pricing.LIVE_TTL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle - startup and shutdown."""

    print("[1/1] Starting RabbitMQ consumer...")
    document_handler = DocumentHandler()
    chat_message_handler = ChatMessageHandler(
        index=document_handler.index,
        qdrant_client=document_handler.qdrant_client,
        vector_store=document_handler.vector_store,
        knowledge_graph=document_handler.knowledge_graph,
    )
    quiz_handler = QuizHandler(
        index=document_handler.index,
        vector_store=document_handler.vector_store,
        qdrant_client=document_handler.qdrant_client,
        embed_model=document_handler.embed_model,
    )
    dispatcher = EventDispatcher(handlers=[
        document_handler,
        chat_message_handler,
        quiz_handler
    ])
    consumer_task = asyncio.create_task(MessageConsumer(dispatcher).start())
    resume_task = asyncio.create_task(document_handler.resume_tree_builds())
    pricing_task = asyncio.create_task(refresh_prices_forever())

    yield

    # Shutdown
    pricing_task.cancel()
    resume_task.cancel()
    consumer_task.cancel()
    try:
        await consumer_task
    except asyncio.CancelledError:
        print("Consumer stopped")

app = FastAPI(
    title="AI Chat Service",
    description="RAG chat service for document analysis",
    version="2.0.0",
    lifespan=lifespan
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
    }


@app.get("/")
async def root():
    """Root endpoint with service info."""
    return {
        "service": "AI Chat Service",
        "version": "2.0.0",
        "status": "running",
        "description": "RAG-powered document analysis and chat"
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )