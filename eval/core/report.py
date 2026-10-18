"""Console, JSON and Markdown rendering of a run."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from eval.core import attribution, metrics

GREEN, YELLOW, RED, DIM, BOLD, RESET = (
    "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"
)


NA = f"{DIM}n/a{RESET}"


def _colour(name: str, value: float | None) -> str:
    # None means the metric does not apply to this system, not that it scored 0.
    if value is None:
        return NA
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
    # a judge outage means missing numbers, not bad ones, so say it on the same line
    for err in rec.get("judge_errors", []):
        print(f"  {RED}WARNING: judge call failed{RESET} {DIM}(datum missing, not zero){RESET}: {err[:90]}")
    if rec.get("abstained"):
        print(f"  {YELLOW}abstained{RESET} {DIM}(answered without asserting any checkable fact){RESET}")

    scores = rec["scores"]
    print(
        f"  correctness {_colour('answer_correctness', scores['answer_correctness'])}"
        f"  faithfulness {_colour('faithfulness', scores['faithfulness'])}"
        f"  relevancy {_colour('answer_relevancy', scores['answer_relevancy'])}"
        f"  ctx-precision {_colour('context_precision', scores['context_precision'])}"
        f"  key-facts {_colour('key_fact_recall', scores['key_fact_recall'])}"
    )
    if rec.get("chronology_score") is not None:
        print(f"  chronology {_colour('_', rec['chronology_score'])}")
    for claim in rec["contradicted_claims"]:
        print(f"  {RED}contradicted:{RESET} {claim[:100]}")
    for bad in rec["forbidden_violations"]:
        print(f"  {RED}forbidden claim asserted:{RESET} {bad}")
    for miss in rec["missed_facts"]:
        print(f"  {YELLOW}- missed:{RESET} {miss}")


def summarise(records: list[dict], meta: dict) -> dict:
    scored = [r for r in records if "scores" in r]
    keys = [
        "answer_correctness", "faithfulness", "answer_relevancy",
        "context_precision", "key_fact_recall", "contradiction_rate",
    ]
    # averaged over the cases where the metric applies, None when it applies to none
    averages: dict[str, float | None] = {}
    for k in keys:
        values = [
            r["scores"][k] for r in scored
            if k in r["scores"] and r["scores"][k] is not None
        ]
        averages[k] = metrics.aggregate(values) if values else None
    # how many answers each average is computed over
    counts = {
        k: sum(1 for r in scored if k in r["scores"] and r["scores"][k] is not None)
        for k in keys
    }
    latencies = [r["latency_ms"] for r in scored]

    # cost and timings only exist for runners that can observe them
    metered = [r["meter"] for r in records if r.get("meter")]
    economics: dict = {}
    if metered:
        # an unpriced model reports None, never 0
        costs = [m["cost_usd"] for m in metered if m.get("cost_usd") is not None]
        stage_names = {k for m in metered for k in m.get("stages_ms", {})}
        economics = {
            "cost_usd_mean": round(sum(costs) / len(costs), 6) if costs else None,
            "cost_usd_total": round(sum(costs), 4) if costs else None,
            "cost_usd_p95": round(metrics.percentile(costs, 95), 6) if costs else None,
            "cost_priced_calls": len(costs),
            "cost_unpriced_calls": len(metered) - len(costs),
            "input_tokens_mean": int(sum(m["input_tokens"] for m in metered) / len(metered)),
            "output_tokens_mean": int(sum(m["output_tokens"] for m in metered) / len(metered)),
            "llm_calls_mean": round(sum(m["llm_calls"] for m in metered) / len(metered), 1),
            "context_chars_mean": int(sum(m["context_chars"] for m in metered) / len(metered)),
            "ttft_ms_p50": int(metrics.percentile([m["ttft_ms"] for m in metered], 50)),
            "ttft_ms_p95": int(metrics.percentile([m["ttft_ms"] for m in metered], 95)),
            "stage_ms_mean": {
                name: int(sum(m.get("stages_ms", {}).get(name, 0) for m in metered) / len(metered))
                for name in sorted(stage_names)
            },
            "cost_by_preset_mean": {
                preset: round(
                    sum(m.get("cost_by_preset", {}).get(preset, 0) for m in metered) / len(metered), 6
                )
                for preset in sorted({p for m in metered for p in m.get("cost_by_preset", {})})
            },
        }

    # attribution over cited answers only
    attributed = [r["attribution"] for r in records
                  if r.get("attribution") and r["attribution"].get("exact_rate") is not None]
    attribution_summary: dict = {}
    if attributed:
        method_totals: dict[str, int] = {}
        for a in attributed:
            for method, count in a.get("methods", {}).items():
                method_totals[method] = method_totals.get(method, 0) + count
        total_citations = sum(a["citations"] for a in attributed)
        attribution_summary = {
            "answers_with_citations": len(attributed),
            "citations_total": total_citations,
            "citations_per_answer": round(total_citations / len(attributed), 2),
            # Share of all citations that land on a specific passage.
            "exact_rate": round(
                sum(method_totals.get(m, 0) for m in attribution.EXACT_METHODS)
                / total_citations, 3) if total_citations else None,
            # share of answers with at least one exact citation
            "verifiable_answer_rate": round(
                sum(1 for a in attributed if a.get("verifiable")) / len(attributed), 3),
            "methods": dict(sorted(method_totals.items())),
        }

    # what the retriever returned, needed to read the hierarchy ablation
    source_totals: dict[str, int] = {}
    for r in records:
        for origin, n in (r.get("node_sources") or {}).items():
            source_totals[origin] = source_totals.get(origin, 0) + n
    retrieval_mix: dict = {}
    if source_totals:
        total_nodes = sum(source_totals.values())
        summary_nodes = sum(v for k, v in source_totals.items() if k != "leaf_chunk")
        retrieval_mix = {
            "nodes_total": total_nodes,
            "by_origin": dict(sorted(source_totals.items())),
            "summary_share": round(summary_nodes / total_nodes, 3) if total_nodes else 0.0,
        }
    depths = {}
    for r in records:
        d = r.get("depth") or ""
        if d:
            depths[d] = depths.get(d, 0) + 1

    # judge outages, shown next to the averages
    judge_errors = sum(len(r.get("judge_errors", [])) for r in records)
    affected = sum(1 for r in records if r.get("judge_errors"))

    return {
        **meta,
        "economics": economics,
        "attribution": attribution_summary,
        "retrieval_mix": retrieval_mix,
        "depths": depths,
        "metric_n": counts,
        "judge_errors": judge_errors,
        "records_with_judge_errors": affected,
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
            "key_fact_recall": averages["key_fact_recall"],
            "answer_correctness": averages["answer_correctness"],
        }),
    }


def print_summary(summary: dict) -> None:
    print("\n" + "=" * 72)
    print(f"  {BOLD}{summary['suite']}{RESET}  |  runner={summary['runner']}  |  {summary['cases']} cases")
    print(f"  {DIM}judge {summary['judge_model']} | rubrics v{summary['rubric_version']} | prompts {summary['prompt_hash']}{RESET}")
    print("-" * 72)
    avg = summary["averages"]
    rows = [
        ("answer correctness", "answer_correctness", avg["answer_correctness"]),
        ("faithfulness", "faithfulness", avg["faithfulness"]),
        ("answer relevancy", "answer_relevancy", avg["answer_relevancy"]),
        ("context precision", "context_precision", avg["context_precision"]),
        ("key-fact recall", "key_fact_recall", avg["key_fact_recall"]),
    ]
    n_by = summary.get("metric_n") or {}
    n_keys = {
        "answer_correctness": "answer_correctness", "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevancy", "context_precision": "context_precision",
        "key_fact_recall": "key_fact_recall",
    }
    for label, key, value in rows:
        threshold = metrics.THRESHOLDS.get(key)
        mark = "" if threshold is None else (f"  {DIM}(>={threshold:.0%}){RESET}")
        n = n_by.get(n_keys.get(key, key))
        shown_n = f"  {DIM}n={n}{RESET}" if n is not None else ""
        print(f"  {label:<20} {_colour(key, value):>16}{mark}{shown_n}")
    attr = summary.get("attribution") or {}
    if attr:
        print(f"  {'citations exact':<20} {attr['exact_rate']:>15.1%}"
              f"  {DIM}(offsets/exact){RESET}  {DIM}n={attr['citations_total']}{RESET}")
        print(f"  {'answers verifiable':<20} {attr['verifiable_answer_rate']:>15.1%}"
              f"  {DIM}(>=1 exact citation){RESET}  {DIM}n={attr['answers_with_citations']}{RESET}")
        breakdown = "  ".join(f"{k}={v}" for k, v in attr["methods"].items())
        print(f"  {DIM}{'':<20} {breakdown}{RESET}")
    mix = summary.get("retrieval_mix") or {}
    if mix:
        origins = "  ".join(f"{k}={v}" for k, v in mix["by_origin"].items())
        print(f"  {'retrieved from':<20} {mix['summary_share']:>15.1%}"
              f"  {DIM}summary nodes{RESET}  {DIM}n={mix['nodes_total']}{RESET}")
        print(f"  {DIM}{'':<20} {origins}{RESET}")
    if summary.get("depths"):
        shown = "  ".join(f"{k}={v}" for k, v in sorted(summary["depths"].items()))
        print(f"  {DIM}{'depth':<20} {shown}{RESET}")
    if avg["contradiction_rate"] is None:
        print(f"  {'contradiction rate':<20} {NA}")
    else:
        print(f"  {'contradiction rate':<20} {RED if avg['contradiction_rate'] > 0.05 else GREEN}"
              f"{avg['contradiction_rate']:.0%}{RESET}")
    if any(v is None for v in avg.values()):
        print(f"  {DIM}n/a = metric does not apply: no retrieval step to measure,"
              f" or every answer abstained{RESET}")
    print("-" * 72)
    print(f"  contradicted claims  {summary['contradicted_claims']}")
    print(f"  abstentions          {summary['abstentions']}  "
          f"{DIM}(asserted nothing; correct on questions the corpus cannot answer){RESET}")
    print(f"  forbidden violations {summary['forbidden_violations']}")
    if summary.get("judge_errors"):
        print(f"  {RED}judge call failures {summary['judge_errors']}{RESET}  "
              f"{DIM}across {summary['records_with_judge_errors']} answer(s): "
              f"those metrics are MISSING, not zero{RESET}")
    print(f"  latency p50 / p95    {summary['latency_p50_ms']} / {summary['latency_p95_ms']} ms")

    econ = summary.get("economics") or {}
    if econ:
        from services.instrumentation import PRICING_SOURCE
        print("-" * 72)
        if econ.get("cost_usd_mean") is None:
            print(f"  cost / query         {DIM}unknown: no price for this model; "
                  f"set LC_PRICING{RESET}")
        else:
            print(f"  cost / query         ${econ['cost_usd_mean']:.5f} mean  |  "
                  f"${econ['cost_usd_p95']:.5f} p95  |  ${econ['cost_usd_total']:.4f} total")
        print(f"  tokens / query       {econ['input_tokens_mean']:,} in  |  "
              f"{econ['output_tokens_mean']:,} out  |  {econ['llm_calls_mean']} LLM calls")
        print(f"  context / query      {econ['context_chars_mean']:,} chars into the generator")
        print(f"  time to first token  {econ['ttft_ms_p50']} / {econ['ttft_ms_p95']} ms  (p50 / p95)")
        stages = econ.get("stage_ms_mean") or {}
        if stages:
            widest = max(stages.values()) or 1
            print(f"  {DIM}stage breakdown (mean ms){RESET}")
            for name, ms in sorted(stages.items(), key=lambda kv: -kv[1]):
                bar = "█" * max(1, int(24 * ms / widest))
                print(f"    {name:<12} {ms:>6} {DIM}{bar}{RESET}")
        by_preset = econ.get("cost_by_preset_mean") or {}
        if by_preset:
            parts = "  ".join(f"{k} ${v:.5f}" for k, v in by_preset.items())
            print(f"  {DIM}cost by preset: {parts}{RESET}")
        print(f"  {DIM}pricing: {PRICING_SOURCE}{RESET}")

    if summary["below_threshold"]:
        print(f"  {RED}below threshold: {', '.join(summary['below_threshold'])}{RESET}")
    print("=" * 72)


def write(out_dir: Path, summary: dict, records: list[dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "records": records}
    json_path = out_dir / "report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    lines = [
        f"# Evaluation: {summary['suite']}", "",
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
        ("Key-fact recall", "key_fact_recall", avg["key_fact_recall"]),
    ]:
        threshold = metrics.THRESHOLDS.get(key)
        shown = "n/a" if value is None else f"{value:.1%}"
        lines.append(f"| {label} | {shown} | {threshold:.0%} |" if threshold else
                     f"| {label} | {shown} | - |")
    cr = avg["contradiction_rate"]
    lines += [
        f"| Contradiction rate | {'n/a' if cr is None else f'{cr:.1%}'} | <=5% |", "",
        f"Latency p50 / p95: **{summary['latency_p50_ms']} / {summary['latency_p95_ms']} ms**", "",
    ]

    attr = summary.get("attribution") or {}
    if attr:
        lines += [
            "## Citation attribution", "",
            "Share of citations that resolve to a specific passage in the source, "
            "scored by the same ranked locator the dashboard uses "
            "(`offsets` > `exact` > `fuzzy` > `region`). Answers that cite nothing "
            "are excluded.", "",
            "| Measure | Value |", "| --- | ---: |",
            f"| Citations scored | {attr['citations_total']} "
            f"across {attr['answers_with_citations']} answers |",
            f"| Citations per answer | {attr['citations_per_answer']} |",
            f"| Resolved exactly (offsets or exact) | {attr['exact_rate']:.1%} |",
            f"| Answers with >=1 exact citation | {attr['verifiable_answer_rate']:.1%} |",
            "", "| Method | Citations |", "| --- | ---: |",
            *[f"| {k} | {v} |" for k, v in attr["methods"].items()], "",
        ]

    econ = summary.get("economics") or {}
    if econ:
        from services.instrumentation import PRICING_SOURCE
        lines += [
            "## Cost and latency", "",
            "| Measure | Value |", "| --- | ---: |",
            f"| Cost per query (mean) | "
            + ("unknown (model not in pricing table) |" if econ.get("cost_usd_mean") is None
               else f"${econ['cost_usd_mean']:.5f} |"),
            f"| Cost per query (p95) | "
            + ("unknown |" if econ.get("cost_usd_p95") is None
               else f"${econ['cost_usd_p95']:.5f} |"),
            f"| Input tokens per query | {econ['input_tokens_mean']:,} |",
            f"| Output tokens per query | {econ['output_tokens_mean']:,} |",
            f"| LLM calls per query | {econ['llm_calls_mean']} |",
            f"| Context into generator | {econ['context_chars_mean']:,} chars |",
            f"| Time to first token (p50/p95) | {econ['ttft_ms_p50']} / {econ['ttft_ms_p95']} ms |",
            "",
            f"Pricing table: {PRICING_SOURCE}", "",
            "| Stage | Mean ms |", "| --- | ---: |",
        ]
        for name, ms in sorted((econ.get("stage_ms_mean") or {}).items(), key=lambda kv: -kv[1]):
            lines.append(f"| {name} | {ms} |")
        lines.append("")

    lines += ["## Per-case", ""]
    for r in records:
        lines.append(f"### `{r['id']}`: {r['question']}")
        lines.append("")
        if r.get("error"):
            lines += [f"> **FAILED:** {r['error']}", ""]
            continue

        s = r["scores"]
        corr = ("abstained (asserted nothing)" if r.get("abstained")
                else "judge failed" if s["answer_correctness"] is None
                else f"{s['answer_correctness']:.0%}")
        faith = "n/a" if s["faithfulness"] is None else f"{s['faithfulness']:.0%}"
        kfr = "judge failed" if s["key_fact_recall"] is None else f"{s['key_fact_recall']:.0%}"
        lines += [
            f"route `{r['route']}` | correctness {corr} | faithfulness {faith} | "
            f"key-facts {kfr} | {r['latency_ms']} ms",
            "",
        ]
        for err in r.get("judge_errors", []):
            lines += [f"> WARNING: **judge call failed**: the affected metrics above are missing, "
                      f"not zero: `{err[:160]}`", ""]

        # expected facts, ticked or crossed
        expected = r.get("expected_facts")
        if expected:
            missed = set(r.get("missed_facts", []))
            lines.append("**Expected facts**")
            lines.append("")
            for fact in expected:
                lines.append(f"- {'[ ]' if fact in missed else '[x]'} {fact}")
            lines.append("")
        elif r.get("missed_facts"):
            lines += ["**Missed facts**", ""] + [f"- [ ] {m}" for m in r["missed_facts"]] + [""]

        lines += ["**Answer**", "", "> " + r["answer"].strip().replace("\n", "\n> "), ""]

        for c in r.get("contradicted_claims", []):
            lines.append(f"- ⛔ **contradicted by the evidence:** {c}")
        for f in r.get("forbidden_violations", []):
            lines.append(f"- ⛔ **asserted a forbidden claim:** {f}")
        if r.get("contradicted_claims") or r.get("forbidden_violations"):
            lines.append("")
        lines.append("---")
        lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines))
    return json_path
