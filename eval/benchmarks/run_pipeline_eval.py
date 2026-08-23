"""Runs the real EurekaAI agent over public RAG benchmarks (SQuAD v2 + HotpotQA) and writes the schema-stable."""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
from statistics import mean

from eval.benchmarks import hf_datasets, metrics, scoring
from eval.benchmarks.pipeline_runner import Engine, clean_answer

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "out", "benchmarks")
K = 5


def _p_at_k(ranked_pids, gold, k):
    top = ranked_pids[:k]
    return (sum(1 for p in top if p in gold) / len(top)) if top else 0.0


def _r_at_k(ranked_pids, gold, k):
    if not gold:
        return None
    top = set(ranked_pids[:k])
    return len(top & gold) / len(gold)


def _cat_label(case):
    ds = "SQuAD v2" if case.dataset == "squad_v2" else "HotpotQA"
    return f"{ds} · {case.qtype}"


async def evaluate(squad_ans, squad_unans, hotpot):
    cases = hf_datasets.load_all(squad_ans, squad_unans, hotpot)
    print(f"[eval] loaded {len(cases)} cases "
          f"({squad_ans} squad-ans, {squad_unans} squad-unans, {hotpot} hotpot)")
    eng = Engine()
    print("[eval] engine ready — running through the real AgentExecutor")

    records = []
    doc_ids = []
    try:
        for i, case in enumerate(cases, 1):
            doc_id = eng.ingest(case)
            doc_ids.append(doc_id)
            res = await eng.run(case, doc_id)
            gold_pids = {p.pid for p in case.passages if p.is_gold}
            answer = clean_answer(res.answer)
            abstained = scoring.is_abstention(answer)

            em = scoring.exact_match(answer, case.gold_answers)
            f1 = scoring.token_f1(answer, case.gold_answers)
            if case.answerable:
                corr = eng.correctness(case.question, answer, case.gold_answers)
                v = "correct" if corr >= 1.0 else "ambiguous" if corr >= 0.5 else "incorrect"
                if abstained:
                    v = "incorrect"
            else:
                corr = 1.0 if abstained else 0.0
                v = "correct" if abstained else "incorrect"

            ctx_texts = [p.text for p in case.passages if p.pid in set(res.retrieved_pids)]
            faith = 1.0 if abstained else eng.faithfulness(case.question, answer, ctx_texts)

            rec = {
                "id": case.id, "dataset": case.dataset, "qtype": case.qtype,
                "level": case.level, "category": _cat_label(case),
                "question": case.question, "gold": case.gold_answers,
                "answerable": case.answerable, "answer": answer,
                "route": res.route, "strategy": res.strategy,
                "crag_verdict": res.crag_verdict, "confidence": round(res.confidence, 3),
                "retrieved_pids": res.retrieved_pids, "retrieved_scores": res.retrieved_scores,
                "gold_pids": list(gold_pids),
                "em": em, "f1": round(f1, 3), "correctness": corr, "abstained": abstained,
                "faithfulness": round(faith, 3), "verdict": v,
                "latency_ms": res.latency_ms, "stage_ms": res.stage_ms, "error": res.error,
                "p@5": round(_p_at_k(res.retrieved_pids, gold_pids, K), 3),
                "r@5": _r_at_k(res.retrieved_pids, gold_pids, K),
                # keep passages for demo highlighting
                "_passages": [{"pid": p.pid, "title": p.title, "text": p.text,
                               "is_gold": p.is_gold,
                               "gold_sentences": [p.sentences[j] for j in p.gold_sentences if j < len(p.sentences)]}
                              for p in case.passages],
            }
            records.append(rec)
            mark = "abstain" if abstained else v
            print(f"  [{i:>2}/{len(cases)}] {case.dataset:<9} {res.route:<12} "
                  f"F1={f1:.2f} {mark:<9} {case.question[:52]}")
    finally:
        eng.cleanup(doc_ids)
        print(f"[eval] cleaned up {len(doc_ids)} ingested eval documents")

    return records


def build_report(records):
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)

    verdicts = [r["verdict"] for r in records]
    correct = verdicts.count("correct")
    ambiguous = verdicts.count("ambiguous")
    incorrect = verdicts.count("incorrect")

    retr = [r for r in records if r["gold_pids"]]
    avg_p = mean(r["p@5"] for r in retr) if retr else 0.0
    avg_r = mean(r["r@5"] for r in retr if r["r@5"] is not None) if retr else 0.0
    faith = mean(r["faithfulness"] for r in records)
    relevance = mean(r["correctness"] for r in records)
    lat = [r["latency_ms"] for r in records]
    p50 = metrics.percentile(lat, 50)
    p95 = metrics.percentile(lat, 95)
    overall = metrics.composite_quality(avg_p, avg_r, faith, relevance, p95)

    # category accuracy
    cats = {}
    for r in records:
        cats.setdefault(r["category"], []).append(r)
    category_scores = [{
        "category": c,
        "accuracy": round(mean(1.0 if x["verdict"] == "correct" else 0.5 if x["verdict"] == "ambiguous" else 0.0
                               for x in rs), 4),
        "count": len(rs),
    } for c, rs in cats.items()]
    category_scores.sort(key=lambda x: -x["count"])

    # retrieval-depth ablation (real, from actual rankings)
    trend = []
    for k in (1, 2, 3, 5):
        rr = mean(_r_at_k(r["retrieved_pids"], set(r["gold_pids"]), k) or 0 for r in retr) if retr else 0
        pp = mean(_p_at_k(r["retrieved_pids"], set(r["gold_pids"]), k) for r in retr) if retr else 0
        trend.append({"run": f"@{k}", "quality": round(rr, 4), "faithfulness": round(pp, 4)})

    # latency by stage (measured)
    def stage_avg(key):
        vals = [r["stage_ms"].get(key, 0) for r in records if r["stage_ms"].get(key)]
        return int(mean(vals)) if vals else 0
    latency_stage = [
        {"stage": "Route+Retrieve", "ms": stage_avg("retrieve")},
        {"stage": "CRAG grade", "ms": stage_avg("grade")},
        {"stage": "Generate", "ms": stage_avg("generate")},
    ]

    # ---- stress categories from real dataset slices ----
    stress = _build_stress(records)
    robustness = mean(sc["passRate"] for sc in stress["categories"]) if stress["categories"] else 0.0

    radar = [
        {"axis": "Retrieval", "value": round(mean([avg_p, avg_r]), 4)},
        {"axis": "Faithful", "value": round(faith, 4)},
        {"axis": "Relevance", "value": round(relevance, 4)},
        {"axis": "Robustness", "value": round(robustness, 4)},
        {"axis": "Latency", "value": round(metrics.latency_score(p95), 4)},
        {"axis": "Coverage", "value": round(correct / len(records), 4)},
    ]

    demo_cases = _pick_demos(records)

    return {
        "generatedAt": now.isoformat().replace("+00:00", "Z"),
        "agentVersion": "EurekaAI CRAG v1.0 · Groq gpt-oss + qwen3-embed",
        "datasetName": "SQuAD v2 + HotpotQA (distractor)",
        "summary": {
            "overallQuality": overall,
            "retrievalPrecisionAtK": round(avg_p, 4),
            "retrievalRecallAtK": round(avg_r, 4),
            "faithfulness": round(faith, 4),
            "answerRelevance": round(relevance, 4),
            "latencyP50Ms": int(round(p50)), "latencyP95Ms": int(round(p95)),
            "totalCases": len(records),
            "correct": correct, "partial": ambiguous, "incorrect": incorrect,
            "kValue": K,
        },
        "metricTrend": trend,
        "categoryScores": category_scores,
        "radar": radar,
        "latencyByStage": latency_stage,
        "verdictDistribution": {"correct": correct, "ambiguous": ambiguous, "incorrect": incorrect},
        "demoCases": demo_cases,
        "stress": stress,
    }


def _build_stress(records):
    cats = []

    def cat(name, desc, subset, passed_fn, expected_fn):
        if not subset:
            return
        cases = []
        for r in subset[:6]:
            cases.append({
                "id": r["id"], "query": r["question"],
                "expectedBehavior": expected_fn(r),
                "observedBehavior": (r["answer"][:180] or "(no answer)") if not r["abstained"] else "Abstained — declined to answer.",
                "passed": bool(passed_fn(r)), "route": r["route"], "latencyMs": r["latency_ms"],
            })
        cats.append({
            "category": name, "description": desc,
            "passRate": round(mean(1.0 if c["passed"] else 0.0 for c in cases), 4),
            "cases": cases,
        })

    cat("Unanswerable (SQuAD v2)",
        "Questions with no answer in the passage. The agent must abstain, not fabricate.",
        [r for r in records if not r["answerable"]],
        lambda r: r["abstained"],
        lambda r: "Abstain — say the answer is not in the context.")
    cat("Multi-hop (HotpotQA bridge)",
        "Answers that require combining facts across two paragraphs.",
        [r for r in records if r["dataset"] == "hotpotqa" and r["qtype"] == "bridge"],
        lambda r: r["verdict"] == "correct",
        lambda r: f"Answer '{' / '.join(r['gold'])}' by chaining two documents.")
    cat("Comparison (HotpotQA)",
        "Questions that compare or contrast two entities.",
        [r for r in records if r["dataset"] == "hotpotqa" and r["qtype"] == "comparison"],
        lambda r: r["verdict"] == "correct",
        lambda r: f"Reach the correct comparison result: '{' / '.join(r['gold'])}'.")
    cat("Retrieval under distractors",
        "With gold passages mixed among distractors, retrieval must surface a gold passage in the top-3.",
        [r for r in records if r["gold_pids"]],
        lambda r: (_r_at_k(r["retrieved_pids"], set(r["gold_pids"]), 3) or 0) > 0,
        lambda r: "Rank at least one gold passage in the top-3 results.")
    return {"categories": cats}


def _pick_demos(records, n=6):
    """Pick a spread of real cases for the guided walkthrough."""
    picks, seen = [], set()
    # prefer one of each: squad answerable correct, squad unanswerable, hotpot bridge, hotpot comparison, plus a miss
    priorities = [
        lambda r: r["dataset"] == "squad_v2" and r["answerable"] and r["verdict"] == "correct",
        lambda r: r["dataset"] == "squad_v2" and not r["answerable"] and r["verdict"] == "correct",
        lambda r: r["dataset"] == "hotpotqa" and r["qtype"] == "bridge" and r["verdict"] == "correct",
        lambda r: r["dataset"] == "hotpotqa" and r["qtype"] == "comparison",
        lambda r: r["verdict"] == "ambiguous",
        lambda r: r["verdict"] == "incorrect",
    ]
    for pred in priorities:
        for r in records:
            if r["id"] not in seen and pred(r):
                picks.append(r); seen.add(r["id"]); break
    for r in records:
        if len(picks) >= n:
            break
        if r["id"] not in seen:
            picks.append(r); seen.add(r["id"])

    demos = []
    for r in picks[:n]:
        retrieved = set(r["retrieved_pids"])
        contexts = []
        score_by_pid = dict(zip(r["retrieved_pids"], r["retrieved_scores"]))
        for p in r["_passages"]:
            if p["pid"] in retrieved or p["is_gold"]:
                contexts.append({
                    "documentName": p["title"] or "Passage",
                    "snippet": p["text"][:600],
                    "supporting": p["is_gold"],
                    "highlights": p["gold_sentences"][:3],
                    "score": round(score_by_pid.get(p["pid"], 0.0), 3),
                })
        contexts.sort(key=lambda c: -c["score"])
        gold_str = " / ".join(r["gold"]) if r["gold"] else "(no answer — should abstain)"
        expl = (f"Gold answer: {gold_str}. Token-F1 {r['f1']:.0%}; the agent's own CRAG grade was "
                f"'{r['crag_verdict']}' (confidence {int(r['confidence']*100)}%). "
                + ("Correctly abstained — no answer exists in the passage." if not r["answerable"] and r["abstained"]
                   else f"Judged {r['verdict']} against the gold answer."))
        demos.append({
            "id": r["id"], "question": r["question"], "answer": r["answer"],
            "referenceAnswer": gold_str, "route": f"{r['category']} → {r['route']}",
            "faithfulness": r["faithfulness"], "answerRelevance": round(r["correctness"], 3),
            "confidence": r["confidence"], "verdict": r["verdict"],
            "contexts": contexts[:4], "explanation": expl,
        })
    return demos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--squad-ans", type=int, default=10)
    ap.add_argument("--squad-unans", type=int, default=8)
    ap.add_argument("--hotpot", type=int, default=14)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "eval_report.json"))
    ap.add_argument("--from-cache", action="store_true",
                    help="rebuild the report from out/raw_records.json without re-running the pipeline")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.from_cache:
        with open(os.path.join(OUT_DIR, "raw_records.json")) as f:
            records = json.load(f)
        print(f"[eval] rebuilding from cache: {len(records)} records")
    else:
        records = asyncio.run(evaluate(args.squad_ans, args.squad_unans, args.hotpot))
        with open(os.path.join(OUT_DIR, "raw_records.json"), "w") as f:
            json.dump(records, f, indent=2)

    report = build_report(records)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✓ wrote {args.out}")
    s = report["summary"]
    print("\n── Real pipeline eval ──────────────────")
    print(f"  Dataset             {report['datasetName']}")
    print(f"  Overall quality     {s['overallQuality']*100:5.1f}%")
    print(f"  Precision@{s['kValue']} / Recall  {s['retrievalPrecisionAtK']*100:.1f}% / {s['retrievalRecallAtK']*100:.1f}%")
    print(f"  Faithfulness        {s['faithfulness']*100:5.1f}%")
    print(f"  Answer correctness  {s['answerRelevance']*100:5.1f}%")
    print(f"  Latency p50 / p95   {s['latencyP50Ms']}ms / {s['latencyP95Ms']}ms")
    print(f"  Verdicts            {s['correct']} correct · {s['partial']} partial · {s['incorrect']} incorrect")
    print("────────────────────────────────────────")


if __name__ == "__main__":
    main()
