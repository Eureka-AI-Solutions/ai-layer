import httpx
import config
from models.document import Document


def build_quiz_callback_body(questions=None, error: str | None = None) -> dict:
    """quiz callback body: camelCase questions on success, {"error": ...} on failure"""
    if error is not None:
        return {"error": error}
    return {
        "questions": [
            {
                "stem": q.stem,
                "options": list(q.options),
                "correctIndex": q.correct_index,
                "explanation": q.explanation,
                "sourceDocumentId": q.source_document_id,
                "sourceChunkId": q.source_chunk_id,
                "sourceStartChar": q.source_start_char,
                "sourceEndChar": q.source_end_char,
            }
            for q in (questions or [])
        ]
    }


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

    async def get_documents_by_status(self, status: str) -> list[Document]:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/documents", params={"status": status}, headers=self.headers)
            response.raise_for_status()
            return [Document.model_validate(doc) for doc in (response.json() or [])]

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
        trace: dict | None = None,
    ) -> bool:
        """Send citations (and the answer trace, when there is one) for the message."""
        payload: dict = {"message_id": message_id, "citations": citations}
        if trace is not None:
            payload["trace"] = trace
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/citations",
                    json=payload,
                    headers=self.headers,
                    timeout=30.0,
                )
                return response.status_code == 201
            except Exception as e:
                print(f"Failed to send citations: {e}")
                return False
            
    async def post_quiz_questions(
        self,
        quiz_id: str,
        questions=None,
        error: str | None = None,
    ) -> bool:
        """Post generated questions (or a failure reason) back to Go's quiz callback."""
        body = build_quiz_callback_body(questions=questions, error=error)
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/quizzes/{quiz_id}/questions",
                    json=body,
                    headers=self.headers,
                    timeout=30.0,
                )
                return response.status_code in (200, 201)
            except Exception as e:
                print(f"Failed to post quiz questions for {quiz_id}: {e}")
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

