"""suite loading and strict validation"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

SUITES_DIR = Path(__file__).resolve().parent.parent / "suites"

_CASE_KEYS = {
    "id", "question", "evidence_terms", "must_include", "must_not_claim",
    "ordered", "notes", "expects_route",
}


@dataclass
class Case:
    id: str
    question: str
    evidence_terms: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)
    must_not_claim: list[str] = field(default_factory=list)
    ordered: bool = False
    expects_route: str = ""
    notes: str = ""


@dataclass
class Suite:
    name: str
    document_name: str
    title: str
    language: str
    cases: list[Case]
    path: Path

    def select(self, ids: set[str] | None) -> list[Case]:
        if not ids:
            return self.cases
        unknown = ids - {c.id for c in self.cases}
        if unknown:
            raise SystemExit(f"unknown case id(s) in suite {self.name!r}: {', '.join(sorted(unknown))}")
        return [c for c in self.cases if c.id in ids]


def available() -> list[str]:
    return sorted(p.stem for p in SUITES_DIR.glob("*.yaml"))


def _strings(raw, path: Path, case_id: str, field: str) -> list[str]:
    """yaml splits [fee, 19,400] on both commas, so every term must be a string"""
    items = list(raw or [])
    bad = [v for v in items if not isinstance(v, str)]
    if bad:
        raise SystemExit(
            f"{path}: case {case_id!r}, {field} contains non-string value(s): {bad}.\n"
            f"A number written with a thousands separator inside a flow sequence is "
            f"split on the comma — write it as \"19,400\" in quotes, or use a block list."
        )
    return items


def load(name_or_path: str) -> Suite:
    path = Path(name_or_path)
    if not path.exists():
        path = SUITES_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise SystemExit(
            f"suite {name_or_path!r} not found. Available: {', '.join(available()) or '(none)'}"
        )

    spec = yaml.safe_load(path.read_text()) or {}
    doc = spec.get("document") or {}
    if not doc.get("name"):
        raise SystemExit(f"{path}: document.name is required (the indexed filename)")

    cases: list[Case] = []
    seen: set[str] = set()
    for i, raw in enumerate(spec.get("questions") or []):
        unknown = set(raw) - _CASE_KEYS
        if unknown:
            raise SystemExit(f"{path}: question #{i} has unknown key(s): {', '.join(sorted(unknown))}")
        if not raw.get("id") or not raw.get("question"):
            raise SystemExit(f"{path}: question #{i} needs both `id` and `question`")
        if raw["id"] in seen:
            raise SystemExit(f"{path}: duplicate question id {raw['id']!r}")
        seen.add(raw["id"])
        cases.append(Case(
            id=raw["id"],
            question=raw["question"],
            evidence_terms=_strings(raw.get("evidence_terms"), path, raw["id"], "evidence_terms"),
            must_include=_strings(raw.get("must_include"), path, raw["id"], "must_include"),
            must_not_claim=_strings(raw.get("must_not_claim"), path, raw["id"], "must_not_claim"),
            ordered=bool(raw.get("ordered")),
            expects_route=raw.get("expects_route", "") or "",
            notes=raw.get("notes", "") or "",
        ))

    if not cases:
        raise SystemExit(f"{path}: no questions defined")

    return Suite(
        name=path.stem,
        document_name=doc["name"],
        title=doc.get("title", doc["name"]),
        language=doc.get("language", "unknown"),
        cases=cases,
        path=path,
    )
