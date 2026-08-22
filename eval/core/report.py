"""Console, JSON and Markdown rendering of a run."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from eval.core import metrics

GREEN, YELLOW, RED, DIM, BOLD, RESET = (
    "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"
)


def _colour(name: str, value: float) -> str:
    threshold = metrics.THRESHOLDS.get(name)
    if threshold is None:
        return f"{value:.0%}"
    if value >= threshold:
        return f"{GREEN}{value:.0%}{RESET}"
    if value >= threshold * 0.75:
        return f"{YELLOW}{value:.0%}{RESET}"
    return f"{RED}{value:.0%}{RESET}"


def print_case(rec: dict) -> None:
    if rec.get("error"):
        print(f"  {RED}FAILED{RESET} {rec['error']}")
        return
    if rec.get("abstained"):
        print(f"  {YELLOW}abstained{RESET} {DIM}— answered without asserting any checkable fact{RESET}")

    scores = rec["scores"]
    print(
        f"  correctness {_colour('answer_correctness', scores['answer_correctness'])}"
        f"  faithfulness {_colour('faithfulness', scores['faithfulness'])}"
        f"  relevancy {_colour('answer_relevancy', scores['answer_relevancy'])}"
        f"  ctx-precision {_colour('context_precision', scores['context_precision'])}"
        f"  key-facts {_colour('context_recall', scores['key_fact_recall'])}"
    )
    if rec.get("chronology_score") is not None:
        print(f"  chronology {_colour('_', rec['chronology_score'])}")
    for claim in rec["contradicted_claims"]:
        print(f"  {RED}✗ contradicted:{RESET} {claim[:100]}")
    for bad in rec["forbidden_violations"]:
        print(f"  {RED}✗ forbidden claim asserted:{RESET} {bad}")
    for miss in rec["missed_facts"]:
        print(f"  {YELLOW}– missed:{RESET} {miss}")


def summarise(records: list[dict], meta: dict) -> dict:
    scored = [r for r in records if "scores" in r]
    keys = [
        "answer_correctness", "faithfulness", "answer_relevancy",
        "context_precision", "key_fact_recall", "contradiction_rate",
    ]
    averages = {
        k: metrics.aggregate([r["scores"][k] for r in scored if k in r["scores"]])
        for k in keys
    }
    latencies = [r["latency_ms"] for r in scored]
    return {
        **meta,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases": len(records),
        "failed_cases": sum(1 for r in records if r.get("error")),
        "averages": averages,
        "contradicted_claims": sum(len(r.get("contradicted_claims", [])) for r in scored),
        "abstentions": sum(1 for r in scored if r.get("abstained")),
        "forbidden_violations": sum(len(r.get("forbidden_violations", [])) for r in scored),
        "latency_p50_ms": int(metrics.percentile(latencies, 50)),
        "latency_p95_ms": int(metrics.percentile(latencies, 95)),
        "below_threshold": metrics.failing({
            "faithfulness": averages["faithfulness"],
            "answer_relevancy": averages["answer_relevancy"],
            "context_precision": averages["context_precision"],
            "context_recall": averages["key_fact_recall"],
            "answer_correctness": averages["answer_correctness"],
        }),
    }


def print_summary(summary: dict) -> None:
    print("\n" + "═" * 72)
    print(f"  {BOLD}{summary['suite']}{RESET}  ·  runner={summary['runner']}  ·  {summary['cases']} cases")
    print(f"  {DIM}judge {summary['judge_model']} · rubrics v{summary['rubric_version']} · prompts {summary['prompt_hash']}{RESET}")
    print("─" * 72)
    avg = summary["averages"]
    rows = [
        ("answer correctness", "answer_correctness", avg["answer_correctness"]),
        ("faithfulness", "faithfulness", avg["faithfulness"]),
        ("answer relevancy", "answer_relevancy", avg["answer_relevancy"]),
        ("context precision", "context_precision", avg["context_precision"]),
        ("key-fact recall", "context_recall", avg["key_fact_recall"]),
    ]
    for label, key, value in rows:
        threshold = metrics.THRESHOLDS.get(key)
        mark = "" if threshold is None else (f"  {DIM}(≥{threshold:.0%}){RESET}")
        print(f"  {label:<20} {_colour(key, value):>16}{mark}")
    print(f"  {'contradiction rate':<20} {RED if avg['contradiction_rate'] > 0.05 else GREEN}"
          f"{avg['contradiction_rate']:.0%}{RESET}")
    print("─" * 72)
    print(f"  contradicted claims  {summary['contradicted_claims']}")
    print(f"  abstentions          {summary['abstentions']}  {DIM}(answered without asserting anything){RESET}")
    print(f"  forbidden violations {summary['forbidden_violations']}")
    print(f"  latency p50 / p95    {summary['latency_p50_ms']} / {summary['latency_p95_ms']} ms")
    if summary["below_threshold"]:
        print(f"  {RED}below threshold: {', '.join(summary['below_threshold'])}{RESET}")
    print("═" * 72)


def write(out_dir: Path, summary: dict, records: list[dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "records": records}
    json_path = out_dir / "report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    lines = [
        f"# Evaluation — {summary['suite']}", "",
        f"- runner: `{summary['runner']}`",
        f"- judge: `{summary['judge_model']}` (rubrics v{summary['rubric_version']}, prompts `{summary['prompt_hash']}`)",
        f"- generated: {summary['generated_at']}", "",
        "| Metric | Score | Threshold |", "| --- | ---: | ---: |",
    ]
    avg = summary["averages"]
    for label, key, value in [
        ("Answer correctness", "answer_correctness", avg["answer_correctness"]),
        ("Faithfulness", "faithfulness", avg["faithfulness"]),
        ("Answer relevancy", "answer_relevancy", avg["answer_relevancy"]),
        ("Context precision", "context_precision", avg["context_precision"]),
        ("Key-fact recall", "context_recall", avg["key_fact_recall"]),
    ]:
        threshold = metrics.THRESHOLDS.get(key)
        lines.append(f"| {label} | {value:.1%} | {threshold:.0%} |" if threshold else
                     f"| {label} | {value:.1%} | — |")
    lines += [
        f"| Contradiction rate | {avg['contradiction_rate']:.1%} | ≤5% |", "",
        f"Latency p50 / p95: **{summary['latency_p50_ms']} / {summary['latency_p95_ms']} ms**", "",
        "## Per-case", "",
    ]
    for r in records:
        lines.append(f"### `{r['id']}` — {r['question']}")
        if r.get("error"):
            lines += [f"> FAILED: {r['error']}", ""]
            continue
        s = r["scores"]
        lines.append(
            f"route `{r['route']}` · correctness {s['answer_correctness']:.0%} · "
            f"faithfulness {s['faithfulness']:.0%} · {r['latency_ms']} ms"
        )
        for c in r["contradicted_claims"]:
            lines.append(f"- ❌ contradicted: {c}")
        for f in r["forbidden_violations"]:
            lines.append(f"- ❌ forbidden: {f}")
        for m in r["missed_facts"]:
            lines.append(f"- ⚠️ missed: {m}")
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines))
    return json_path
