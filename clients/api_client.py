import httpx
from typing import AsyncGenerator
import config
from models.document import Document


class APIClient:
    """HTTP client for sending responses back to the Go API."""

    def __init__(self):
        self.base_url = config.GO_API_URL
        self.headers = {
            "Content-Type": "application/json",
            "X-Service-Token": config.GO_API_KEY or "",
        }

    async def get_user_document_ids(self, user_id: str) -> list[Document]:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/user/{user_id}/documents", headers=self.headers)
            response.raise_for_status()
            data = response.json()
            if not data:
                return []
            return [Document.model_validate(doc) for doc in data]

    async def update_document_status(
        self,
        document_id: str,
        status: str,
        progress: int = 0,
    ) -> bool:
        """Update document processing status."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.patch(
                    f"{self.base_url}/document/status",
                    json={
                        "document_id": document_id,
                        "status": status,
                        "progress": progress,
                    },
                    headers=self.headers,
                    timeout=10.0,
                )
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to update document status: {e}")
                return False

    async def save_document_content(self, document_id: str, content: str) -> bool:
        """offsets in citations index into this exact string"""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/document/content",
                    json={"document_id": document_id, "content": content},
                    headers=self.headers,
                    timeout=60.0,
                )
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to save document content: {e}")
                return False

    async def send_step(
        self,
        message_id: str,
        session_id: str,
        step: str,
    ) -> bool:
        """Send a pipeline step update for SSE broadcast."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/stream/chunk",
                    json={
                        "message_id": message_id,
                        "session_id": session_id,
                        "chunk": "",
                        "done": False,
                        "step": step,
                    },
                    headers=self.headers,
                    timeout=10.0,
                )
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to send step: {e}")
                return False

    async def send_chunk(
        self,
        message_id: str,
        session_id: str,
        chunk: str,
        done: bool = False,
    ) -> bool:
        """Send a single chunk to the API for SSE broadcast."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/stream/chunk",
                    json={
                        "message_id": message_id,
                        "session_id": session_id,
                        "chunk": chunk,
                        "done": done,
                    },
                    headers=self.headers,
                    timeout=10.0,
                )
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to send chunk: {e}")
                return False

    async def send_error(
        self,
        message_id: str,
        session_id: str,
        error: str,
    ) -> bool:
        """Send an error event to close the client's SSE connection with an error message."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/stream/chunk",
                    json={
                        "message_id": message_id,
                        "session_id": session_id,
                        "chunk": "",
                        "done": False,
                        "error": error,
                    },
                    headers=self.headers,
                    timeout=10.0,
                )
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to send error: {e}")
                return False

    async def send_complete_message(
        self,
        message_id: str,
        session_id: str,
        content: str,
    ) -> str | None:
        """Send complete message to be saved in database."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/message/complete",
                    json={
                        "messageId": message_id,
                        "sessionId": session_id,
                        "sender": "assistant",
                        "content": content,
                    },
                    headers=self.headers,
                    timeout=30.0,
                )
                if response.status_code == 201:
                    data = response.json()
                    return data.get("id")
                return None
            except Exception as e:
                print(f"Failed to send complete message: {e}")
                return None

    async def send_citations(
        self,
        message_id: str,
        citations: list[dict],
    ) -> bool:
        """Send citations (and the answer trace, when there is one) for the message."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/citations",
                    json={
                        "message_id": message_id,
                        "citations": citations,
                    },
                    headers=self.headers,
                    timeout=30.0,
                )
                return response.status_code == 201
            except Exception as e:
                print(f"Failed to send citations: {e}")
                return False
            
    async def update_chat_title(
            self, 
            session_id: str | None,
            title: str
        ) -> bool:
        if session_id is None:
            return False
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.patch(
                    f"{self.base_url}/chat/{session_id}/update-title",
                    json={"title": title},
                    headers=self.headers,
                    timeout=30.0,
                )
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to update chat title for session {session_id}. Error: {e}")
                return False

