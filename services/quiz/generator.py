"""whole-document mcq generation with bounded top-up passes"""

import difflib
import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError, field_validator, model_validator

from services.llm_provider import get_llm
from services.quiz.prompts import QUIZ_GENERATION_PROMPT

BATCH_SIZE = 5
SECTIONS_PER_ZONE = 6
MAX_MATERIAL_CHARS = 900

# Bounded top-up: total _run_pass calls per generate(), including the first.
MAX_ATTEMPTS = 4

_KEY_ALIASES = {
    "correctIndex": "correct_index",
    "answer_index": "correct_index",
    "sourceNumber": "source_number",
    "source": "source_number",
    "block": "source_number",
    "sourceChunkId": "source_chunk_id",
    "sourceDocumentId": "source_document_id",
}


class QuizQuestion(BaseModel):
    stem: str
    options: list[str]
    correct_index: int
    explanation: str = ""
    source_number: int = 0
    source_document_id: str = ""
    source_chunk_id: str = ""
    source_start_char: int = -1
    source_end_char: int = -1

    @field_validator("stem", "explanation", mode="before")
    @classmethod
    def _strip_text(cls, v):
        return v.strip() if isinstance(v, str) else v

    @field_validator("source_number", mode="before")
    @classmethod
    def _digits_only(cls, v):
        if isinstance(v, str):
            m = re.search(r"\d+", v)
            return int(m.group()) if m else 0
        return v

    @field_validator("stem")
    @classmethod
    def _stem_present(cls, v):
        if not v:
            raise ValueError("empty stem")
        return v

    @field_validator("options")
    @classmethod
    def _four_distinct_options(cls, v):
        opts = [str(o).strip() for o in v]
        if len(opts) != 4:
            raise ValueError("need exactly 4 options")
        if any(not o for o in opts):
            raise ValueError("blank option")
        # Near-dupes (spacing, punctuation, casing) are dropped; the top-up loop backfills.
        if len({_norm_option(o) for o in opts}) != 4:
            raise ValueError("duplicate options")
        return opts

    @model_validator(mode="after")
    def _index_in_range(self):
        if not 0 <= self.correct_index <= 3:
            raise ValueError("correct_index out of range")
        return self


@dataclass
class _Material:
    chunk_id: str
    text: str
    document_id: str
    start_char: int
    end_char: int
    zone: str


def _int_or(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _zone_for(i: int, total: int) -> str:
    if total <= 0:
        return "body"
    ratio = i / total
    if ratio < 1 / 3:
        return "start"
    if ratio < 2 / 3:
        return "middle"
    return "end"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def _norm_option(o: str) -> str:
    # strip, collapse internal whitespace, drop trailing punctuation, case-fold
    s = re.sub(r"\s+", " ", str(o).strip())
    s = re.sub(r"[^\w)]+$", "", s)
    return s.casefold()


def _stems_close(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    return na == nb or difflib.SequenceMatcher(None, na, nb).ratio() >= 0.85


class QuizGenerator:
    def __init__(self, hierarchical_searcher, summarizer, llm=None):
        self.hierarchical_searcher = hierarchical_searcher
        self.summarizer = summarizer
        self.llm = llm or get_llm("reasoning")

    async def generate(
        self,
        document_ids: list[str],
        n: int,
        difficulty: str = "medium",
        topic: str = "",
    ) -> list[QuizQuestion]:
        material = await self._gather_material(document_ids)
        if not material:
            return []

        kept: list[QuizQuestion] = []
        for _ in range(MAX_ATTEMPTS):
            if len(kept) >= n:
                break
            before = len(kept)
            more = await self._run_pass(material, n - before, difficulty, topic)
            kept = self._dedup(kept + more)
            if len(kept) == before:
                break  # a pass with zero net progress; more attempts will not help

        if len(kept) < n:
            print(f"[QuizGenerator] short quiz: wanted {n}, kept {len(kept)}")

        kept = self._resolve_sources(kept, material)
        return kept[:n]

    async def _run_pass(self, material, target, difficulty, topic) -> list[QuizQuestion]:
        out: list[QuizQuestion] = []
        while len(out) < target:
            ask = min(BATCH_SIZE, target - len(out))
            parsed = self._parse((await self._call_llm(material, ask, difficulty, topic)))
            if not parsed:
                break
            out.extend(parsed)
        return out

    async def _call_llm(self, material, count, difficulty, topic) -> str:
        blocks = "\n\n".join(
            f"[{i}] ({m.zone})\n{m.text[:MAX_MATERIAL_CHARS]}"
            for i, m in enumerate(material, start=1)
        )
        prompt = QUIZ_GENERATION_PROMPT.format(
            count=count,
            difficulty=difficulty or "medium",
            topic=topic or "the material as a whole",
            material=blocks,
        )
        return (await self.llm.acomplete(prompt)).text

    @staticmethod
    def _parse(raw: str) -> list[QuizQuestion]:
        text = (raw or "").strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        if fenced:
            text = fenced.group(1).strip()
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            text = text[start : end + 1]
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return []
        if isinstance(data, dict):
            data = data.get("questions", [data])
        if not isinstance(data, list):
            return []

        out: list[QuizQuestion] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            remapped = {_KEY_ALIASES.get(k, k): v for k, v in item.items()}
            try:
                out.append(QuizQuestion(**remapped))
            except (ValidationError, TypeError):
                continue
        return out

    def _dedup(self, questions: list[QuizQuestion]) -> list[QuizQuestion]:
        kept: list[QuizQuestion] = []
        for q in questions:
            if any(_stems_close(q.stem, k.stem) for k in kept):
                continue
            kept.append(q)
        return kept

    @staticmethod
    def _resolve_sources(questions, material) -> list[QuizQuestion]:
        # the llm echoes block numbers, not chunk ids, map them back here
        fallback_doc = next((m.document_id for m in material if m.document_id), "")
        for q in questions:
            m = material[q.source_number - 1] if 1 <= q.source_number <= len(material) else None
            if m:
                q.source_chunk_id = m.chunk_id
                q.source_document_id = m.document_id or fallback_doc
                if m.start_char >= 0 and m.end_char > m.start_char:
                    q.source_start_char, q.source_end_char = m.start_char, m.end_char
                else:
                    q.source_start_char, q.source_end_char = -1, -1
            else:
                q.source_chunk_id = ""
                q.source_document_id = q.source_document_id or fallback_doc
                q.source_start_char, q.source_end_char = -1, -1
        return questions

    async def _gather_material(self, document_ids: list[str]) -> list[_Material]:
        material: list[_Material] = []
        seen: set[str] = set()

        for doc_id in document_ids:
            try:
                zones = await self.hierarchical_searcher.fetch_distributed_sections(
                    doc_id, samples_per_zone=SECTIONS_PER_ZONE
                )
            except Exception as e:
                print(f"[QuizGenerator] section fetch failed for {doc_id}: {e}")
                zones = {}
            for zone_name, points in (zones or {}).items():
                for p in points:
                    payload = getattr(p, "payload", None) or {}
                    summary = payload.get("summary", "")
                    cid = str(getattr(p, "id", "") or "")
                    if not summary or not cid or cid in seen:
                        continue
                    seen.add(cid)
                    material.append(_Material(
                        chunk_id=cid,
                        text=summary,
                        document_id=payload.get("doc_id", doc_id),
                        start_char=_int_or(payload.get("start_char"), -1),
                        end_char=_int_or(payload.get("end_char"), -1),
                        zone=zone_name,
                    ))

        try:
            chunk_nodes = await self.summarizer._sample_chunks_for_summary(document_ids)
        except Exception as e:
            print(f"[QuizGenerator] chunk sampling failed: {e}")
            chunk_nodes = []

        total = len(chunk_nodes)
        for i, nws in enumerate(chunk_nodes):
            node = getattr(nws, "node", nws)
            cid = str(getattr(node, "node_id", "") or getattr(node, "id_", "") or f"chunk-{i}")
            if cid in seen:
                continue
            seen.add(cid)
            meta = getattr(node, "metadata", {}) or {}
            material.append(_Material(
                chunk_id=cid,
                text=getattr(node, "text", ""),
                document_id=meta.get("id", "") or (document_ids[0] if document_ids else ""),
                start_char=_int_or(meta.get("start_char"), -1),
                end_char=_int_or(meta.get("end_char"), -1),
                zone=_zone_for(i, total),
            ))

        return material
