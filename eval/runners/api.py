"""Full-stack runner: drives the system the way the dashboard does."""
from __future__ import annotations

import json
import os
import time

import httpx

from eval.runners.base import RunOutcome

DEFAULT_URL = "http://localhost:8080/api"
STREAM_TIMEOUT_S = 180.0


class ApiRunner:
    name = "api"

    def __init__(self):
        self.base = os.getenv("EVAL_API_URL", DEFAULT_URL).rstrip("/")
        email = os.getenv("EVAL_API_EMAIL")
        password = os.getenv("EVAL_API_PASSWORD")
        if not email or not password:
            raise SystemExit(
                "The api runner needs EVAL_API_EMAIL and EVAL_API_PASSWORD in the "
                "environment.\nUse a dedicated test account, not a real one:\n"
                "  export EVAL_API_EMAIL=... EVAL_API_PASSWORD=..."
            )
        self._email, self._password = email, password
        self.client = httpx.AsyncClient(timeout=60.0, follow_redirects=True)
        self.token = ""
        self.user_id = ""
        self._sessions: list[str] = []

    async def login(self) -> None:
        r = await self.client.post(
            f"{self.base}/v1/login",
            json={"email": self._email, "password": self._password},
        )
        if r.status_code != 200:
            raise SystemExit(f"login failed ({r.status_code}): {r.text[:200]}")
        data = r.json()
        self.token = data.get("token", "")
        self.user_id = (data.get("user") or {}).get("id", "")
        if not self.token:
            raise SystemExit("login succeeded but returned no token")
        self.client.headers["Authorization"] = f"Bearer {self.token}"

    async def resolve_document(self, doc_name: str) -> str:
        if not self.token:
            await self.login()
        r = await self.client.get(f"{self.base}/v1/documents")
        r.raise_for_status()
        for doc in r.json() or []:
            if doc.get("name") == doc_name:
                if doc.get("status") != "ready":
                    raise SystemExit(
                        f"Document {doc_name!r} is {doc.get('status')!r}, not ready. "
                        f"Wait for ingestion to finish."
                    )
                return doc["id"]
        raise SystemExit(f"Document {doc_name!r} not found on the account {self._email}")

    async def ask(self, question: str, doc_id: str) -> RunOutcome:
        started = time.perf_counter()
        try:
            created = await self.client.post(f"{self.base}/v1/chat/message", json={
                "content": question,
                "sender": "user",
                "sessionId": "",
                "userId": self.user_id,
                "documentIds": [doc_id],
            })
            if created.status_code != 201:
                raise RuntimeError(f"POST /chat/message → {created.status_code}: {created.text[:200]}")

            payload = created.json()
            session_id = payload["session"]["id"]
            message_id = payload["message"]["id"]
            self._sessions.append(session_id)

            answer, steps = await self._consume_stream(message_id, session_id)

            msgs = await self.client.get(f"{self.base}/v1/chat/{session_id}/messages")
            msgs.raise_for_status()
            citations: list[dict] = []
            for m in msgs.json() or []:
                if m.get("sender") == "assistant":
                    citations = m.get("sources") or citations

            return RunOutcome(
                answer=answer.strip(),
                route=",".join(steps[:3]),      # pipeline steps stand in for the route
                strategy=steps[-1] if steps else "",
                contexts=[c.get("chunkContent", "") for c in citations],
                citations=citations,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as e:
            return RunOutcome(
                answer="", latency_ms=int((time.perf_counter() - started) * 1000),
                error=f"{type(e).__name__}: {e}",
            )

    async def _consume_stream(self, message_id: str, session_id: str) -> tuple[str, list[str]]:
        url = (f"{self.base}/v1/chat/stream"
               f"?message_id={message_id}&session_id={session_id}&token={self.token}")
        answer, steps = "", []
        event = ""

        async with self.client.stream("GET", url, timeout=STREAM_TIMEOUT_S) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = line[5:].strip()
                    if event == "message":
                        try:
                            answer += json.loads(data)
                        except json.JSONDecodeError:
                            answer += data
                    elif event == "step":
                        steps.append(data)
                    elif event == "error":
                        raise RuntimeError(f"stream error: {data}")
                    elif event == "done":
                        break
        return answer, steps

    async def aclose(self) -> None:
        """Delete the sessions this run created so the account stays clean."""
        for session_id in self._sessions:
            try:
                await self.client.delete(f"{self.base}/v1/chat/{session_id}")
            except httpx.HTTPError:
                pass
        await self.client.aclose()
