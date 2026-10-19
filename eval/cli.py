"""
eval entrypoint

    python -m eval.cli list
    python -m eval.cli run --suite meridian
    python -m eval.cli run --suite meridian --case a1_oncall_window --repeat 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

os.environ.setdefault("LLM_PROVIDER", "groq")

from qdrant_client import AsyncQdrantClient

import config
from services.llm_provider import get_llm


from eval.core import attribution, dataset, evidence, metrics, report, rubrics
from eval.core.contract import VerdictCache, build_contract
from eval.core.judge import Judge

OUT_ROOT = Path(__file__).resolve().parent / "out"


def build_judge_llm():
    if not config.EVAL_JUDGE_MODEL:
        # judge: same model, reasoning effort capped low and a 2048-token budget
        return get_llm("judge")

    from llama_index.llms.openai_like import OpenAILike

    return OpenAILike(
        model=config.EVAL_JUDGE_MODEL,
        api_base=config.EVAL_JUDGE_API_BASE,
        api_key=config.EVAL_JUDGE_API_KEY,
        temperature=0.0,
        is_chat_model=True,
        max_tokens=4096,
    )



def make_runner(kind: str, client: AsyncQdrantClient, args=None):
    if kind == "pipeline":
        from eval.runners.pipeline import PipelineRunner
        return PipelineRunner(client, force_strategy=getattr(args, "strategy", "") or "")
    if kind == "longcontext":
        from eval.runners.longcontext import LongContextRunner
        return LongContextRunner(
            system=getattr(args, "system", "") or "gemini",
            corpus_dir=getattr(args, "corpus", ""),
            model=getattr(args, "model", ""),
            rpm=getattr(args, "rpm", 0),
        )
    if kind == "transcript":
        path = getattr(args, "transcript", "")
        if not path:
            raise SystemExit("--runner transcript requires --transcript <file>")
        from eval.runners.transcript import TranscriptRunner
        return TranscriptRunner(path)
    raise SystemExit(f"unknown runner {kind!r} (expected: pipeline, transcript, longcontext)")


async def evaluate_case(case, outcome, gold_excerpts: str, judge: Judge,
                        source_text: str = "") -> dict:
    rec: dict = {
        "id": case.id,
        "question": case.question,
        "route": outcome.route,
        "strategy": outcome.strategy,
        "depth": getattr(outcome, "depth", ""),
        "node_sources": getattr(outcome, "node_sources", {}) or {},
        "latency_ms": outcome.latency_ms,
        "answer": outcome.answer,
    }
    if outcome.meter:
        rec["meter"] = outcome.meter
    if outcome.error:
        rec["error"] = outcome.error
        return rec
    if not outcome.answer.strip():
        rec["error"] = "empty answer"
        return rec

    before = len(judge.failures)

    # Correctness: claims vs independently retrieved source excerpts.
    correctness = await judge.claims_against("correctness", gold_excerpts, outcome.answer)

    # long-context runs retrieve nothing, so these are n/a not zero
    context_blob = "\n\n---\n\n".join(outcome.contexts)
    has_contexts = bool(context_blob)
    faithfulness = (
        await judge.claims_against("faithfulness", context_blob, outcome.answer)
        if has_contexts else None
    )

    relevancy = await judge.answer_relevancy(case.question, outcome.answer)
    useful = await judge.context_precision(case.question, outcome.contexts) if has_contexts else None
    covered, violated = await judge.checklist(outcome.answer, case.must_include, case.must_not_claim)

    # abstention is asked, an empty claim list can also be a judge misfire
    no_claims = (not correctness.failed) and (not correctness.claims)
    declined = await judge.declined(case.question, outcome.answer) if no_claims else False
    abstained = bool(declined) if declined is not None else no_claims

    # the judge says it answered but correctness found nothing, drop the datum
    disputed = (declined is False) and no_claims
    if disputed:
        judge.failures.append(
            f"correctness: no claims extracted from a {len(outcome.answer)}-char "
            f"answer the abstention rubric says is substantive ({case.id})"
        )

    def _ratio(claimset, fn):
        if claimset is None or claimset.failed:
            return None
        return round(fn(claimset.verdicts), 3)

    rec["scores"] = {
        "answer_correctness": None if (correctness.failed or abstained or disputed)
        else round(metrics.claim_ratio(correctness.verdicts), 3),
        "contradiction_rate": None if (correctness.failed or abstained or disputed)
        else round(metrics.contradiction_rate(correctness.verdicts), 3),
        # an abstention has no claims to score, so n/a not 0.0
        "faithfulness": None if abstained else _ratio(faithfulness, metrics.claim_ratio),
        "answer_relevancy": None if relevancy is None else round(relevancy, 3),
        "context_precision": round(metrics.context_precision(useful), 3) if useful else None,
        "key_fact_recall": None if covered is None
        else round(metrics.key_fact_recall(covered, case.must_include), 3),
    }
    # declining an answerable question still counts as a key-fact miss
    rec["abstained"] = abstained
    rec["abstention_source"] = "judged" if declined is not None else "inferred"
    if disputed:
        rec["disputed"] = True
    rec["claims"] = correctness.claims
    rec["contradicted_claims"] = correctness.of("contradicted")
    rec["unsupported_claims"] = correctness.of("unsupported")
    rec["expected_facts"] = list(case.must_include)
    rec["covered_facts"] = (
        [] if covered is None else [f for i, f in enumerate(case.must_include) if i in covered]
    )
    rec["missed_facts"] = (
        [] if covered is None else [f for i, f in enumerate(case.must_include) if i not in covered]
    )
    rec["forbidden_violations"] = (
        [] if violated is None
        else [case.must_not_claim[i] for i in violated if 0 <= i < len(case.must_not_claim)]
    )
    # attribution needs no judge call, absent when a system exposes no citations
    if outcome.citations and source_text:
        rec["attribution"] = attribution.score_citations(source_text, outcome.citations)

    if case.expects_route and outcome.route:
        rec["route_ok"] = case.expects_route == outcome.route
    if case.ordered and case.must_include:
        order = await judge.ordering(outcome.answer, case.must_include)
        rec["chronology_score"] = None if order is None else round(metrics.ordering_score(order), 3)

    # failed judge calls for this answer, kept on the record
    if len(judge.failures) > before:
        rec["judge_errors"] = judge.failures[before:]
    return rec


async def run(args) -> int:
    suite = dataset.load(args.suite)
    cases = suite.select({c.strip() for c in args.case.split(",") if c.strip()} or None)

    client = AsyncQdrantClient(url=config.QDRANT_STORE_URL)
    runner = make_runner(args.runner, client, args)

    judge_llm = build_judge_llm()
    contract = build_contract(getattr(judge_llm, "model", "unknown"), rubrics.ALL)
    # runner names contain colons, which break paths on windows
    safe_runner = re.sub(r"[^A-Za-z0-9._-]+", "-", runner.name)
    if getattr(args, "label", ""):
        safe_runner += "-" + re.sub(r"[^A-Za-z0-9._-]+", "-", args.label)
    out_dir = OUT_ROOT / suite.name / safe_runner

    # a small debug run must never overwrite a full run
    existing = out_dir / "report.json"
    planned = len(cases) * args.repeat
    if existing.exists() and not args.force:
        try:
            prior = json.loads(existing.read_text())["summary"].get("cases", 0)
        except (json.JSONDecodeError, OSError, KeyError):
            prior = 0
        if prior > planned:
            raise SystemExit(
                f"refusing to overwrite {existing}: it holds {prior} cases and this "
                f"run would write {planned}. Use --label <name> to write alongside "
                f"it, or --force to replace it."
            )
    cache = VerdictCache(out_dir / "judge-cache.json", contract, enabled=not args.no_cache)
    judge = Judge(judge_llm, cache)

    records: list[dict] = []
    partial_path = out_dir / "records.partial.jsonl"

    print(f"suite   {suite.name}: {suite.title} ({suite.language})")
    print(f"runner  {runner.name}")
    print(f"judge   {contract.model} | rubrics v{contract.rubric_version} | prompts {contract.prompt_hash}")

    try:
        doc_id = await runner.resolve_document(suite.document_name)
        print(f"document {suite.document_name} -> {doc_id}")

        # gold evidence comes from the corpus on disk when given, else the index
        labels: dict[int, str] | None = None
        if getattr(args, "corpus", ""):
            text, spans, labels = evidence.load_corpus(args.corpus)
            print(f"reference text from corpus {args.corpus}: "
                  f"{len(text):,} chars across {len(labels)} files\n")
        else:
            text, spans = await evidence.load_document(client, suite.document_name)
            print(f"reference text rebuilt from index: {len(text):,} chars\n")

        # write after every answer so a crash keeps the paid results
        out_dir.mkdir(parents=True, exist_ok=True)
        partial_path.unlink(missing_ok=True)

        for case in cases:
            for attempt in range(args.repeat):
                label = f"{case.id}" if args.repeat == 1 else f"{case.id} ({attempt + 1}/{args.repeat})"
                print(f"> {label}: {case.question}")
                outcome = await runner.ask(case.question, doc_id)
                excerpts = evidence.gather(text, spans, case.evidence_terms, labels=labels)
                if not excerpts:
                    # zero excerpts would make every claim unsupported
                    print(f"  WARNING: no gold evidence matched for {case.id}: "
                          f"check `evidence_terms` in the suite")
                gold = "\n\n---\n\n".join(e.render() for e in excerpts)
                judge.sample = attempt
                rec = await evaluate_case(case, outcome, gold, judge, source_text=text)
                rec["attempt"] = attempt + 1
                rec["evidence_excerpts"] = len(excerpts)
                report.print_case(rec)
                records.append(rec)
                with partial_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print()
    except KeyboardInterrupt:
        print(f"\n\ninterrupted: {len(records)} answer(s) kept in {partial_path}")
    finally:
        await runner.aclose()
        cache.flush()

    if not records:
        print("no answers collected; nothing to report")
        return 1

    meta = {"suite": suite.name, "runner": runner.name, **contract.as_dict()}
    summary = report.summarise(records, meta)
    report.print_summary(summary)
    if judge.failures:
        print(f"\nWARNING: judge errors ({len(judge.failures)} of {judge.calls} calls, "
              f"{judge.retried} retries): {judge.failures[0]}")
    # Judge spend, estimated from characters at ~4 chars/token.
    if judge.prompt_chars:
        from services import pricing
        rate = pricing.rate_for(contract.model, "open_router")[0]
        tin, tout = judge.prompt_chars / 4, judge.reply_chars / 4
        cost = f"${(tin * rate[0] + tout * rate[1]) / 1e6:.4f}" if rate else "unpriced"
        print(f"\njudge spend  ~{tin/1000:.0f}k in / {tout/1000:.0f}k out tokens "
              f"| {judge.calls} calls | {cost}  ({contract.model})")
        summary["judge_cost"] = {
            "input_tokens_est": int(tin), "output_tokens_est": int(tout),
            "calls": judge.calls, "model": contract.model,
        }

    path = report.write(out_dir, summary, records)
    print(f"\nreport -> {path}")
    print(f"markdown -> {path.with_name('report.md')}")

    # too many judge failures fails the run
    scored = sum(1 for r in records if "scores" in r)
    affected = summary.get("records_with_judge_errors", 0)
    rate = affected / max(1, scored)
    if scored and rate > args.max_judge_failures:
        print(f"\nFAIL: {affected} of {scored} answers had a judge call fail "
              f"({rate:.0%}), exceeding --max-judge-failures "
              f"{args.max_judge_failures:.0%}. Re-run to fill the holes: the cache "
              f"keeps every verdict that did succeed, so only the failures are re-asked.")
        return 1

    correctness = summary["averages"]["answer_correctness"]
    if args.fail_under and (correctness is None or correctness < args.fail_under):
        print(f"\nFAIL: correctness below --fail-under {args.fail_under:.0%}")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="eval", description="EurekaAI evaluation harness")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list available suites")

    t = sub.add_parser("template", help="write a blank transcript for hand-collected answers")
    t.add_argument("--suite", required=True)
    t.add_argument("--out", required=True, help="path to write the JSON template to")
    t.add_argument("--system", default="", help="label for the system being transcribed")

    r = sub.add_parser("run", help="run a suite")
    r.add_argument("--suite", required=True, help="suite name or path to a YAML file")
    r.add_argument("--runner", default="pipeline",
                   choices=["pipeline", "transcript", "longcontext"],
                   help="pipeline = AgentExecutor in-process; "
                        "transcript = replay hand-collected answers; "
                        "longcontext = whole corpus in the prompt via a provider API")
    r.add_argument("--system", default="", help="longcontext backend: gemini, openai or claude")
    r.add_argument("--model", default="", help="override the model id for --runner longcontext")
    r.add_argument("--rpm", type=int, default=0,
                   help="cap requests per minute for --runner longcontext. Free tiers are "
                        "strict (Gemini allows 5/min); without this the quota burns in "
                        "seconds and every later case fails. 0 = unpaced.")
    r.add_argument("--transcript", default="", help="transcript file, for --runner transcript")
    r.add_argument("--corpus", default="",
                   help="directory of .md files to build gold evidence from, instead of the "
                        "index. Use this for cross-system comparison so no system is judged "
                        "against its own view of the corpus.")
    r.add_argument("--case", default="", help="comma-separated case ids")
    r.add_argument("--repeat", type=int, default=1,
                   help="runs per case; generation is stochastic, so >1 is advised for reporting")
    r.add_argument("--no-cache", action="store_true", help="ignore cached judge verdicts")
    r.add_argument("--strategy", default="",
                   help="pin the initial retrieval strategy, bypassing the router "
                        "(e.g. raptor_search, hierarchical_search). Use this to compare "
                        "retrievers directly: with the router in the loop, how often each "
                        "one runs is itself a variable and confounds the comparison.")
    r.add_argument("--label", default="",
                   help="suffix for the output directory, so a variant run "
                        "(an ablation, a different corpus) sits alongside the baseline "
                        "instead of replacing it")
    r.add_argument("--force", action="store_true",
                   help="overwrite an existing report that holds more cases than this run")
    r.add_argument("--max-judge-failures", type=float, default=0.02,
                   help="exit 1 if more than this share of answers had a judge call fail "
                        "(default 0.02). Failed calls leave holes in the averages; a run "
                        "with many of them measures the judge's uptime, not the system.")
    r.add_argument("--fail-under", type=float, default=0.0,
                   help="exit 1 if mean answer correctness falls below this (0-1), for CI")

    args = ap.parse_args()
    if args.command == "list":
        for name in dataset.available():
            suite = dataset.load(name)
            print(f"  {name:<12} {suite.title}  ({len(suite.cases)} cases, {suite.language})")
        return 0
    if args.command == "template":
        from eval.runners.transcript import write_template
        suite = dataset.load(args.suite)
        path = write_template(suite, Path(args.out), args.system)
        print(f"wrote {len(suite.cases)} blank answers -> {path}")
        return 0
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
