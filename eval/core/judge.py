"""llm judge: rubric prompts with json repair, caching and failure isolation"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

from eval.core import rubrics
from eval.core.contract import VerdictCache


@dataclass
class ClaimSet:
    claims: list[dict] = field(default_factory=list)
    # the judge couldn't be asked or parsed, unlike an empty claims list which is a real verdict
    failed: bool = False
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


class _Unparseable:
    """Sentinel: the judge replied, but not with JSON."""


UNPARSEABLE = _Unparseable()


class Judge:
    """Rubric execution against one judge model; `failures` lists every call that could not complete."""

    def __init__(self, llm, cache: VerdictCache, retries: int = 4, backoff: float = 2.0):
        self.llm = llm
        self.cache = cache
        self.retries = retries
        self.backoff = backoff
        self.failures: list[str] = []
        self.calls = 0
        self.retried = 0
        # judge spend, counted in characters and priced at the judge model's rate
        self.prompt_chars = 0
        self.reply_chars = 0
        # The repeat index is part of the cache key, so --repeat N buys N independent verdicts.
        self.sample = 0

    async def _ask(self, rubric: str, prompt: str) -> str:
        """One judge call, retried on rate limits and 5xx, which arrive in bursts on a shared key."""
        cached = self.cache.get(rubric, self._key(prompt))
        if cached is not None:
            return cached

        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                self.calls += 1
                response = (await self.llm.acomplete(prompt)).text
                if not (response or "").strip():
                    raise RuntimeError("judge returned an empty response")
                self.prompt_chars += len(prompt)
                self.reply_chars += len(response)
                return response
            except Exception as e:
                last = e
                if attempt == self.retries - 1:
                    break
                self.retried += 1
                delay = self.backoff ** attempt
                print(f"  [judge] {rubric}: {type(e).__name__} — retry "
                      f"{attempt + 1}/{self.retries - 1} in {delay:.0f}s")
                await asyncio.sleep(delay)

        raise RuntimeError(f"{type(last).__name__}: {last}") from last

    def _key(self, prompt: str) -> str:
        """Cache payload: the prompt, scoped to which repeat is being scored."""
        return f"{self.sample}\x00{prompt}"

    async def _json(self, rubric: str, prompt: str, empty, shape=None):
        """ask and parse, transport failures and unparseable replies return UNPARSEABLE"""
        try:
            raw = await self._ask(rubric, prompt)
        except Exception as e:
            self.failures.append(f"{rubric}: {e}")
            return UNPARSEABLE

        parsed = parse_json(raw, UNPARSEABLE)
        if parsed is UNPARSEABLE:
            self.failures.append(f"{rubric}: unparseable reply: {raw[:120]!r}")
            return UNPARSEABLE
        if shape is not None and not shape(parsed):
            self.failures.append(f"{rubric}: wrong shape: {raw[:120]!r}")
            return UNPARSEABLE
        self.cache.put(rubric, self._key(prompt), raw)
        return parsed

    async def claims_against(self, rubric: str, source_text: str, answer: str) -> ClaimSet:
        key = "evidence" if rubric == "correctness" else "context"
        prompt = rubrics.ALL[rubric].format(**{key: source_text[:24000], "answer": answer[:12000]})
        raw = await self._json(rubric, prompt, [], shape=lambda v: isinstance(v, list))
        if raw is UNPARSEABLE:
            return ClaimSet(failed=True, error=self.failures[-1] if self.failures else "judge failed")
        return ClaimSet(claims=[c for c in raw if isinstance(c, dict) and c.get("verdict")])

    async def declined(self, question: str, answer: str) -> bool | None:
        """did the system decline? None when the judge couldn't be reached"""
        prompt = rubrics.ABSTENTION.format(question=question, answer=answer[:12000])
        blob = await self._json(
            "abstention", prompt, {},
            shape=lambda v: isinstance(v, dict) and isinstance(v.get("declined"), bool),
        )
        if blob is UNPARSEABLE:
            return None
        return bool(blob["declined"])

    async def answer_relevancy(self, question: str, answer: str) -> float | None:
        prompt = rubrics.ANSWER_RELEVANCY.format(question=question, answer=answer[:12000])
        # a dict with no score is a malformed reply, not a relevancy of zero
        blob = await self._json(
            "answer_relevancy", prompt, {},
            shape=lambda v: isinstance(v, dict) and "score" in v,
        )
        if blob is UNPARSEABLE:
            return None
        try:
            return max(0.0, min(1.0, float(blob["score"])))
        except (TypeError, ValueError):
            self.failures.append("answer_relevancy: score was not a number")
            return None

    # total budget, chunks shown whole like the agent's own grader
    _CONTEXT_BUDGET_CHARS = 24_000

    async def context_precision(self, question: str, chunks: list[str]) -> list[bool] | None:
        if not chunks:
            return []
        per_chunk = max(1200, self._CONTEXT_BUDGET_CHARS // len(chunks))
        listed = "\n\n".join(f"[{i + 1}] {c[:per_chunk]}" for i, c in enumerate(chunks))
        prompt = rubrics.CONTEXT_PRECISION.format(question=question, chunks=listed)
        # the reply must key on chunk numbers, otherwise it's malformed
        blob = await self._json(
            "context_precision", prompt, {},
            shape=lambda v: isinstance(v, dict)
            and any(str(i + 1) in v for i in range(len(chunks))),
        )
        if blob is UNPARSEABLE:
            return None
        return [bool(blob.get(str(i + 1), False)) for i in range(len(chunks))]

    async def checklist(
        self, answer: str, required: list[str], forbidden: list[str]
    ) -> tuple[list[int] | None, list[int] | None]:
        prompt = rubrics.CHECKLIST.format(
            answer=answer[:12000],
            required="\n".join(f"{i}. {r}" for i, r in enumerate(required)) or "(none)",
            forbidden="\n".join(f"{i}. {f}" for i, f in enumerate(forbidden)) or "(none)",
        )
        # covered must be a list, anything else is a failed call
        blob = await self._json(
            "checklist", prompt, {},
            shape=lambda v: isinstance(v, dict)
            and isinstance(v.get("covered", []), list)
            and isinstance(v.get("violated", []), list),
        )
        if blob is UNPARSEABLE:
            return None, None
        covered = [i for i in blob.get("covered") or [] if isinstance(i, int)]
        violated = [i for i in blob.get("violated") or [] if isinstance(i, int)]
        return covered, violated

    async def ordering(self, answer: str, events: list[str]) -> list[int] | None:
        prompt = rubrics.ORDERING.format(
            answer=answer[:12000],
            events="\n".join(f"{i}. {e}" for i, e in enumerate(events)),
        )
        blob = await self._json("ordering", prompt, [], shape=lambda v: isinstance(v, list))
        if blob is UNPARSEABLE:
            return None
        return [i for i in blob if isinstance(i, int)]
