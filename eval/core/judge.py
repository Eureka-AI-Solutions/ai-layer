"""llm judge: rubric prompts with json repair, caching and failure isolation"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from eval.core import rubrics
from eval.core.contract import VerdictCache


@dataclass
class ClaimSet:
    claims: list[dict] = field(default_factory=list)
    error: str = ""

    @property
    def verdicts(self) -> list[str]:
        return [c.get("verdict", "unsupported") for c in self.claims]

    def of(self, verdict: str) -> list[str]:
        return [c.get("claim", "") for c in self.claims if c.get("verdict") == verdict]


def parse_json(raw: str, fallback):
    """Models wrap JSON in prose or code fences more often than not."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return fallback


class Judge:
    def __init__(self, llm, cache: VerdictCache):
        self.llm = llm
        self.cache = cache
        self.failures: list[str] = []

    async def _ask(self, rubric: str, prompt: str) -> str:
        cached = self.cache.get(rubric, prompt)
        if cached is not None:
            return cached
        response = (await self.llm.acomplete(prompt)).text
        self.cache.put(rubric, prompt, response)
        return response

    async def _json(self, rubric: str, prompt: str, fallback):
        try:
            return parse_json(await self._ask(rubric, prompt), fallback)
        except Exception as e:
            self.failures.append(f"{rubric}: {type(e).__name__}: {e}")
            return fallback

    async def claims_against(self, rubric: str, source_text: str, answer: str) -> ClaimSet:
        key = "evidence" if rubric == "correctness" else "context"
        prompt = rubrics.ALL[rubric].format(**{key: source_text[:24000], "answer": answer[:12000]})
        raw = await self._json(rubric, prompt, [])
        claims = [c for c in raw if isinstance(c, dict) and c.get("verdict")] if isinstance(raw, list) else []
        return ClaimSet(claims=claims)

    async def answer_relevancy(self, question: str, answer: str) -> float:
        prompt = rubrics.ANSWER_RELEVANCY.format(question=question, answer=answer[:12000])
        blob = await self._json("answer_relevancy", prompt, {})
        try:
            return max(0.0, min(1.0, float(blob.get("score", 0.0))))
        except (TypeError, ValueError):
            return 0.0

    async def context_precision(self, question: str, chunks: list[str]) -> list[bool]:
        if not chunks:
            return []
        listed = "\n\n".join(f"[{i + 1}] {c[:1200]}" for i, c in enumerate(chunks))
        prompt = rubrics.CONTEXT_PRECISION.format(question=question, chunks=listed)
        blob = await self._json("context_precision", prompt, {})
        if not isinstance(blob, dict):
            return []
        return [bool(blob.get(str(i + 1), False)) for i in range(len(chunks))]

    async def checklist(self, answer: str, required: list[str], forbidden: list[str]) -> tuple[list[int], list[int]]:
        prompt = rubrics.CHECKLIST.format(
            answer=answer[:12000],
            required="\n".join(f"{i}. {r}" for i, r in enumerate(required)) or "(none)",
            forbidden="\n".join(f"{i}. {f}" for i, f in enumerate(forbidden)) or "(none)",
        )
        blob = await self._json("checklist", prompt, {})
        if not isinstance(blob, dict):
            return [], []
        covered = [i for i in blob.get("covered", []) if isinstance(i, int)]
        violated = [i for i in blob.get("violated", []) if isinstance(i, int)]
        return covered, violated

    async def ordering(self, answer: str, events: list[str]) -> list[int]:
        prompt = rubrics.ORDERING.format(
            answer=answer[:12000],
            events="\n".join(f"{i}. {e}" for i, e in enumerate(events)),
        )
        blob = await self._json("ordering", prompt, [])
        return [i for i in blob if isinstance(i, int)] if isinstance(blob, list) else []
