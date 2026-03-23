"""
FastAPI application entry point for the AI Chat Service.
"""
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.handlers.chat_message_handler import ChatMessageHandler
from app.handlers.dispatcher import EventDispatcher
from app.handlers.document_handler import DocumentHandler
from consumer import MessageConsumer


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
    dispatcher = EventDispatcher(handlers=[
        document_handler,
        chat_message_handler
    ])
    consumer_task = asyncio.create_task(MessageConsumer(dispatcher).start())

    yield

    # Shutdown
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