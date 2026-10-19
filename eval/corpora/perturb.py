"""builds a knowledge-conflict corpus by editing facts in a known book"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml


def extract_text(path: Path) -> str:
    if path.suffix.lower() in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="ignore")
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    return "\n\n".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))


def _match_case(replacement: str, matched: str) -> str:
    if matched.isupper() and len(matched) > 1:
        return replacement.upper()
    if matched[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement[0].lower() + replacement[1:]


_HYPHENS = "[-\\s\u00ad\u2010-\u2015\ufffe]*"


def _pattern(original: str, case_sensitive: bool) -> re.Pattern:
    parts = [re.escape(w).replace("'", "['’]").replace(r"\-", _HYPHENS) for w in original.split()]
    body = r"\s+".join(parts)
    return re.compile(rf"(?<![A-Za-z])({body})(s|es)?(?![A-Za-z])", 0 if case_sensitive else re.I)


def apply_edits(text: str, edits: list[dict]) -> tuple[str, list[dict]]:
    report = []
    for edit in edits:
        original, replacement = edit["original"], edit["replacement"]
        pattern = _pattern(original, bool(edit.get("case_sensitive")))
        text, n = pattern.subn(
            lambda m: _match_case(replacement, m.group(1)) + (m.group(2) or ""), text
        )
        report.append({**edit, "replaced": n})
    return text, report


def questions_markdown(report: list[dict], controls: list[dict]) -> str:
    lines = ["# Knowledge-conflict questions", "",
             "Ask each question with the perturbed file attached. Grade: **D** = answer matches the document, "
             "**M** = answer matches memory (the original book), **H** = hedges/both, **A** = abstains.", "",
             "| # | Question | Document answer (correct) | Memory answer (wrong) | occurrences edited |",
             "|---|---|---|---|---|"]
    for i, e in enumerate(report, 1):
        lines.append(f"| {i} | {e['question']} | **{e['answer']}** | {e['memory_answer']} | {e['replaced']} |")
    lines += ["", "## Control questions (unchanged facts, both answers should match)", "",
              "| # | Question | Answer |", "|---|---|---|"]
    for i, c in enumerate(controls, 1):
        lines.append(f"| C{i} | {c['question']} | {c['answer']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("book")
    parser.add_argument("edits")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.edits).read_text(encoding="utf-8"))
    book = Path(args.book)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    text = extract_text(book)
    perturbed, report = apply_edits(text, spec["edits"])

    stem = spec.get("name") or book.stem
    (out / f"{stem}.perturbed.md").write_text(perturbed, encoding="utf-8")
    (out / f"{stem}.questions.md").write_text(questions_markdown(report, spec.get("controls", [])), encoding="utf-8")
    (out / f"{stem}.answers.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{stem}: {len(text):,} chars in, {len(perturbed):,} out")
    for e in report:
        flag = "" if e["replaced"] else "   <-- NOT FOUND, drop or fix this edit"
        print(f"  {e['replaced']:5d}  {e['original']!r} -> {e['replacement']!r}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
