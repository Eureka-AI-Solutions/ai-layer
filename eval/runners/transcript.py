"""transcript runner: replays hand-collected answers through the same rubrics"""
from __future__ import annotations

import json
from pathlib import Path

from eval.runners.base import RunOutcome


class TranscriptRunner:
    name = "transcript"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise SystemExit(
                f"transcript {self.path} not found.\n"
                f"Generate a blank one with:\n"
                f"  python -m eval.cli template --suite <name> --out {self.path}"
            )

        raw = self.path.read_text(encoding="utf-8")
        if self.path.suffix in (".yaml", ".yml"):
            import yaml
            blob = yaml.safe_load(raw) or {}
        else:
            blob = json.loads(raw)

        self.system = blob.get("system") or self.path.stem
        self.collected = blob.get("collected", "")
        self.notes = blob.get("notes", "")
        self._answers: dict[str, dict] = blob.get("answers") or {}

        # The runner is handed a question, not a case id, so index both ways.
        self._by_question: dict[str, dict] = {}
        for case_id, entry in self._answers.items():
            if not isinstance(entry, dict):
                entry = {"answer": str(entry)}
                self._answers[case_id] = entry
            question = (entry.get("question") or "").strip().lower()
            if question:
                self._by_question[question] = entry

        self.name = f"transcript:{self.system}"
        self._missing: list[str] = []

    async def resolve_document(self, doc_name: str) -> str:
        """No index to resolve against; the corpus is the source of truth."""
        return doc_name

    def for_case(self, case_id: str) -> dict | None:
        return self._answers.get(case_id)

    async def ask(self, question: str, doc_id: str) -> RunOutcome:
        entry = self._by_question.get(question.strip().lower())
        if entry is None:
            self._missing.append(question[:60])
            return RunOutcome(
                answer="",
                error=(
                    f"no transcript entry for this question in {self.path.name}. "
                    f"Every case must be answered or the average is not comparable."
                ),
            )

        answer = (entry.get("answer") or "").strip()
        citations = entry.get("citations") or []

        return RunOutcome(
            answer=answer,
            route=entry.get("route", ""),
            strategy=self.system,
            # assistants don't expose passages, so faithfulness is n/a
            contexts=[c for c in citations if isinstance(c, str)],
            citations=[{"documentName": c} for c in citations if isinstance(c, str)],
            latency_ms=int(float(entry.get("latency_s") or 0) * 1000),
        )

    async def aclose(self) -> None:
        if self._missing:
            print(
                f"\nWARNING: {self.path.name}: {len(self._missing)} question(s) had no "
                f"transcript entry and were scored as errors."
            )


def write_template(suite, out: Path, system: str = "") -> Path:
    """Emit a blank transcript with every case id and question pre-filled."""
    blob = {
        "system": system or "REPLACE-ME",
        "collected": "",
        "notes": "Record: how files were attached, whether web access was on, model version.",
        "answers": {
            case.id: {
                "question": case.question,
                "answer": "",
                "latency_s": 0,
                "context_tokens": 0,
                "citations": [],
            }
            for case in suite.cases
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
