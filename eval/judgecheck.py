"""validate the judge against human labels"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("LLM_PROVIDER", "groq")

OUT_ROOT = Path(__file__).resolve().parent / "out"


# sampling

def cmd_sample(args) -> int:
    from eval.core import dataset

    suite = dataset.load(args.suite)
    cases = {c.id: c for c in suite.cases}

    rows = []
    for report in sorted((OUT_ROOT / args.suite).glob("*/report.json")):
        system = report.parent.name
        for r in json.loads(report.read_text())["records"]:
            if "scores" not in r or not r.get("expected_facts"):
                continue
            # skip records whose checklist call failed, there is nothing to validate
            if r["scores"].get("key_fact_recall") is None or r.get("judge_errors"):
                continue
            covered = set(r.get("covered_facts", []))
            rows.append({
                "system": system,
                "case": r["id"],
                "stratum": r["id"][0],
                "question": r["question"],
                "answer": r["answer"],
                "required_facts": r["expected_facts"],
                # What the judge said, one bool per required fact, in order.
                "judge_covered": [f in covered for f in r["expected_facts"]],
                # fill in by hand: true where the answer conveys the fact, null skips the row
                "human_covered": None,
            })

    if not rows:
        raise SystemExit(f"no scored records with required facts found under {OUT_ROOT / args.suite}")

    # stratify by stratum and system so no system dominates the sample
    buckets: dict[tuple, list] = defaultdict(list)
    for row in rows:
        buckets[(row["stratum"], row["system"])].append(row)
    rng = random.Random(args.seed)
    for b in buckets.values():
        rng.shuffle(b)

    picked, keys = [], sorted(buckets)
    while len(picked) < args.n and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(picked) < args.n:
                picked.append(buckets[k].pop())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in picked:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    spread = Counter(r["stratum"] for r in picked)
    print(f"wrote {len(picked)} rows -> {out}")
    print(f"strata: {dict(sorted(spread.items()))}")
    print(f"pairs to label: {sum(len(r['required_facts']) for r in picked)}")
    print("\nFill in `human_covered` on each line: a list of true/false the same "
          "length as `required_facts`.\nRows left null are skipped.")
    return 0


# agreement arithmetic

def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Chance-corrected agreement between two binary labellings; None when one rater used a single label."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def _pairs(rows, judge_key="judge_covered"):
    ours, theirs, meta = [], [], []
    for row in rows:
        human = row.get("human_covered")
        judge = row.get(judge_key)
        if not isinstance(human, list) or not isinstance(judge, list):
            continue
        if len(human) != len(row["required_facts"]) or len(judge) != len(row["required_facts"]):
            continue
        for i, fact in enumerate(row["required_facts"]):
            ours.append(bool(judge[i]))
            theirs.append(bool(human[i]))
            meta.append((row, i, fact))
    return ours, theirs, meta


def _report(judge_labels, human_labels, meta, title: str) -> None:
    n = len(judge_labels)
    if not n:
        raise SystemExit("no labelled rows found; fill in `human_covered` first")
    agree = sum(1 for a, b in zip(judge_labels, human_labels) if a == b)
    k = cohen_kappa(judge_labels, human_labels)
    fp = [m for m, a, b in zip(meta, judge_labels, human_labels) if a and not b]
    fn = [m for m, a, b in zip(meta, judge_labels, human_labels) if b and not a]

    print(f"\n{title}")
    print("-" * 72)
    print(f"  pairs compared      {n}")
    print(f"  raw agreement       {agree / n:.1%}")
    print(f"  Cohen's kappa       {'undefined (one rater used a single label)' if k is None else f'{k:.3f}'}")
    print(f"  judge says covered, reference says not   {len(fp)}  (inflates recall)")
    print(f"  reference says covered, judge says not   {len(fn)}  (deflates recall)")
    if k is not None:
        verdict = ("substantial or better - safe to report" if k >= 0.8 else
                   "moderate - usable, but state kappa in the write-up" if k >= 0.6 else
                   "poor - do not report numbers from this judge")
        print(f"  verdict             {verdict}")

    for label, items in (("judge over-credits", fp), ("judge under-credits", fn)):
        if items:
            print(f"\n  {label}:")
            for row, _i, fact in items[:6]:
                print(f"    [{row['system'][:26]}] {row['case']}: {fact[:64]}")
                print(f"        answer: {row['answer'][:90]!r}")


def cmd_score(args) -> int:
    rows = [json.loads(line) for line in Path(args.labels).read_text().splitlines() if line.strip()]
    judge, human, meta = _pairs(rows)
    _report(judge, human, meta, "JUDGE vs HUMAN LABELS")
    return 0


# second-judge replay

async def _replay(rows, model: str, api_base: str, api_key: str, concurrency: int):
    from llama_index.llms.openai_like import OpenAILike

    from eval.core import rubrics
    from eval.core.contract import VerdictCache, build_contract
    from eval.core.judge import Judge

    llm = OpenAILike(model=model, api_base=api_base, api_key=api_key,
                     temperature=0.0, is_chat_model=True, max_tokens=4096)
    contract = build_contract(model, rubrics.ALL)
    cache_path = OUT_ROOT / "judgecheck" / f"{model.replace('/', '-')}.json"
    cache = VerdictCache(cache_path, contract)
    judge = Judge(llm, cache)

    sem = asyncio.Semaphore(concurrency)

    async def one(row):
        async with sem:
            covered, _violated = await judge.checklist(row["answer"], row["required_facts"], [])
        if covered is None:
            return None
        return [i in covered for i in range(len(row["required_facts"]))]

    results = await asyncio.gather(*(one(r) for r in rows))
    cache.flush()
    return results, judge


def cmd_replay(args) -> int:
    import config

    rows = [json.loads(line) for line in Path(args.labels).read_text().splitlines() if line.strip()]
    results, judge = asyncio.run(_replay(
        rows, args.model,
        args.api_base or config.EVAL_JUDGE_API_BASE,
        args.api_key or config.EVAL_JUDGE_API_KEY,
        args.concurrency,
    ))
    for row, res in zip(rows, results):
        row["replay_covered"] = res

    if judge.failures:
        print(f"WARNING: {len(judge.failures)} judge call(s) failed and are excluded: {judge.failures[0]}")

    # against the reference judge, tells whether swapping judges changes anything
    a, b, meta = [], [], []
    for row in rows:
        ref, rep = row.get("judge_covered"), row.get("replay_covered")
        if not isinstance(ref, list) or not isinstance(rep, list):
            continue
        for i, fact in enumerate(row["required_facts"]):
            a.append(bool(rep[i]))
            b.append(bool(ref[i]))
            meta.append((row, i, fact))
    _report(a, b, meta, f"{args.model}  vs  REFERENCE JUDGE")

    # And against human labels, where they exist.
    ha, hb, hmeta = _pairs(rows, judge_key="replay_covered")
    if ha:
        _report(ha, hb, hmeta, f"{args.model}  vs  HUMAN LABELS")

    if args.out:
        Path(args.out).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print(f"\nreplayed labels -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="eval.judgecheck", description="validate the LLM judge")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="draw a stratified sample of answers to label by hand")
    s.add_argument("--suite", required=True)
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)

    c = sub.add_parser("score", help="judge vs your hand labels")
    c.add_argument("--labels", required=True)

    r = sub.add_parser("replay", help="re-judge the sample with another model")
    r.add_argument("--labels", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--api-base", default="")
    r.add_argument("--api-key", default="")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--out", default="")

    args = ap.parse_args()
    return {"sample": cmd_sample, "score": cmd_score, "replay": cmd_replay}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
