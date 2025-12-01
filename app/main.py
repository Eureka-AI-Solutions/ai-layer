# main.py
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.ai.ai import ai_engine
from app.api.api_client import api_client
from app.consumer import start_consumer
from app.documents import document_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting application...")

    print("Initializing API client...")
    await api_client.initialize()

    print("Initializing document client...")
    document_client.initialize()

    print("Initializing AI engine...")
    await ai_engine.initialize()

    print("Starting RabbitMQ consumer...")
    consumer_task = asyncio.create_task(start_consumer())

    print("Application ready")

    yield

    print("Shutting down application...")

    consumer_task.cancel()
    try:
        await consumer_task
    except asyncio.CancelledError:
        print("Consumer task cancelled")

    await ai_engine.shutdown()

    print("Application stopped")


app = FastAPI(
    title="AI Chat Service",
    description="LangGraph-powered chat service with RAG",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "ai_engine": ai_engine is not None and ai_engine.graph is not None,
        "document_client": document_client is not None
    }


@app.get("/")
async def root():
    return {
        "service": "AI Chat Service",
        "status": "running",
        "version": "1.0.0"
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