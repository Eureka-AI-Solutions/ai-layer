"""
eval entrypoint

    python -m eval.cli list
    python -m eval.cli run --suite meridian
    python -m eval.cli run --suite meridian --case a1_oncall_window --repeat 3
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

os.environ.setdefault("LLM_PROVIDER", "groq")

from qdrant_client import AsyncQdrantClient

import config
from services.llm_provider import get_llm

from eval.core import dataset, evidence, metrics, report, rubrics
from eval.core.contract import VerdictCache, build_contract
from eval.core.judge import Judge

OUT_ROOT = Path(__file__).resolve().parent / "out"


def make_runner(kind: str, client: AsyncQdrantClient):
    if kind == "pipeline":
        from eval.runners.pipeline import PipelineRunner
        return PipelineRunner(client)
    if kind == "api":
        from eval.runners.api import ApiRunner
        return ApiRunner()
    raise SystemExit(f"unknown runner {kind!r} (expected: pipeline, api)")


async def evaluate_case(case, outcome, gold_excerpts: str, judge: Judge) -> dict:
    rec: dict = {
        "id": case.id,
        "question": case.question,
        "route": outcome.route,
        "strategy": outcome.strategy,
        "latency_ms": outcome.latency_ms,
        "answer": outcome.answer,
    }
    if outcome.error:
        rec["error"] = outcome.error
        return rec
    if not outcome.answer.strip():
        rec["error"] = "empty answer"
        return rec

    # Correctness: claims vs independently retrieved source excerpts.
    correctness = await judge.claims_against("correctness", gold_excerpts, outcome.answer)
    # long-context runs retrieve nothing, so these are n/a not zero
    context_blob = "\n\n---\n\n".join(outcome.contexts)
    faithfulness = (
        await judge.claims_against("faithfulness", context_blob, outcome.answer)
        if context_blob else None
    )

    relevancy = await judge.answer_relevancy(case.question, outcome.answer)
    useful = await judge.context_precision(case.question, outcome.contexts)
    covered, violated = await judge.checklist(outcome.answer, case.must_include, case.must_not_claim)

    rec["scores"] = {
        "answer_correctness": round(metrics.claim_ratio(correctness.verdicts), 3),
        "contradiction_rate": round(metrics.contradiction_rate(correctness.verdicts), 3),
        "faithfulness": round(metrics.claim_ratio(faithfulness.verdicts), 3) if faithfulness else 0.0,
        "answer_relevancy": round(relevancy, 3),
        "context_precision": round(metrics.context_precision(useful), 3),
        "key_fact_recall": round(metrics.key_fact_recall(covered, case.must_include), 3),
    }
    rec["abstained"] = not correctness.claims
    rec["claims"] = correctness.claims
    rec["contradicted_claims"] = correctness.of("contradicted")
    rec["unsupported_claims"] = correctness.of("unsupported")
    rec["missed_facts"] = [
        f for i, f in enumerate(case.must_include) if i not in covered
    ]
    rec["forbidden_violations"] = [
        case.must_not_claim[i] for i in violated if 0 <= i < len(case.must_not_claim)
    ]
    if case.expects_route and outcome.route:
        rec["route_ok"] = case.expects_route == outcome.route
    if case.ordered and case.must_include:
        order = await judge.ordering(outcome.answer, case.must_include)
        rec["chronology_score"] = round(metrics.ordering_score(order), 3)
    return rec


async def run(args) -> int:
    suite = dataset.load(args.suite)
    cases = suite.select({c.strip() for c in args.case.split(",") if c.strip()} or None)

    client = AsyncQdrantClient(url=config.QDRANT_STORE_URL)
    runner = make_runner(args.runner, client)

    judge_llm = get_llm("reasoning")
    contract = build_contract(getattr(judge_llm, "model", "unknown"), rubrics.ALL)
    out_dir = OUT_ROOT / suite.name / runner.name
    cache = VerdictCache(out_dir / "judge-cache.json", contract, enabled=not args.no_cache)
    judge = Judge(judge_llm, cache)

    print(f"suite   {suite.name} — {suite.title} ({suite.language})")
    print(f"runner  {runner.name}")
    print(f"judge   {contract.model} · rubrics v{contract.rubric_version} · prompts {contract.prompt_hash}")

    try:
        doc_id = await runner.resolve_document(suite.document_name)
        print(f"document {suite.document_name} → {doc_id}")

        text, spans = await evidence.load_document(client, suite.document_name)
        print(f"reference text rebuilt: {len(text):,} chars\n")

        records: list[dict] = []
        for case in cases:
            for attempt in range(args.repeat):
                label = f"{case.id}" if args.repeat == 1 else f"{case.id} ({attempt + 1}/{args.repeat})"
                print(f"▸ {label}: {case.question}")
                outcome = await runner.ask(case.question, doc_id)
                excerpts = evidence.gather(text, spans, case.evidence_terms)
                gold = "\n\n---\n\n".join(e.render() for e in excerpts)
                rec = await evaluate_case(case, outcome, gold, judge)
                rec["attempt"] = attempt + 1
                rec["evidence_excerpts"] = len(excerpts)
                report.print_case(rec)
                records.append(rec)
                print()
    finally:
        await runner.aclose()
        cache.flush()

    meta = {"suite": suite.name, "runner": runner.name, **contract.as_dict()}
    summary = report.summarise(records, meta)
    report.print_summary(summary)
    if judge.failures:
        print(f"\n⚠ judge errors ({len(judge.failures)}): {judge.failures[0]}")
    path = report.write(out_dir, summary, records)
    print(f"\nreport → {path}")
    print(f"markdown → {path.with_name('report.md')}")

    if args.fail_under and summary["averages"]["answer_correctness"] < args.fail_under:
        print(f"\nFAIL: correctness below --fail-under {args.fail_under:.0%}")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="eval", description="EurekaAI evaluation harness")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list available suites")

    r = sub.add_parser("run", help="run a suite")
    r.add_argument("--suite", required=True, help="suite name or path to a YAML file")
    r.add_argument("--runner", default="pipeline", choices=["pipeline", "api"],
                   help="pipeline = AgentExecutor in-process; api = full stack via the Go API")
    r.add_argument("--case", default="", help="comma-separated case ids")
    r.add_argument("--repeat", type=int, default=1,
                   help="runs per case; generation is stochastic, so >1 is advised for reporting")
    r.add_argument("--no-cache", action="store_true", help="ignore cached judge verdicts")
    r.add_argument("--fail-under", type=float, default=0.0,
                   help="exit 1 if mean answer correctness falls below this (0-1), for CI")

    args = ap.parse_args()
    if args.command == "list":
        for name in dataset.available():
            suite = dataset.load(name)
            print(f"  {name:<12} {suite.title}  ({len(suite.cases)} cases, {suite.language})")
        return 0
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
