"""cross-system comparison from finished runs, nothing is re-judged"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

OUT_ROOT = Path(__file__).resolve().parent / "out"

STRATA = {
    "a": "local-factual", "b": "counter-prior", "c": "cross-document",
    "d": "disambiguation", "e": "abstention", "f": "aggregation",
    "g": "rare-entity",
}
ABSTENTION_STRATUM = "e"


def _stratum(case_id: str) -> str:
    return case_id[0].lower()


def _mean(xs):
    return statistics.mean(xs) if xs else None


def _fmt(v, pct=True):
    if v is None:
        return "—"
    return f"{v:.0%}" if pct else f"{v:.3f}"


def cluster_bootstrap_ci(by_question: dict[str, list[float]], iters: int = 2000,
                         seed: int = 0) -> tuple[float, float] | None:
    """95% ci, resampling questions so repeats of one question stay together"""
    keys = [k for k, v in by_question.items() if v]
    if len(keys) < 3:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        picked = [rng.choice(keys) for _ in keys]
        vals = [x for k in picked for x in by_question[k]]
        if vals:
            means.append(statistics.mean(vals))
    if not means:
        return None
    means.sort()
    return means[int(0.025 * len(means))], means[int(0.975 * len(means))]


class SystemResult:
    def __init__(self, label: str, path: Path):
        blob = json.loads(path.read_text())
        self.label = label
        self.path = path
        self.summary = blob["summary"]
        self.records = blob["records"]
        self.judge_model = self.summary.get("judge_model", "?")
        self.prompt_hash = self.summary.get("prompt_hash", "?")

        self.scored = [r for r in self.records if "scores" in r]
        self.errored = [r for r in self.records if r.get("error")]
        self.questions = sorted({r["id"] for r in self.records})
        self.repeats = (
            max(len([r for r in self.records if r["id"] == q]) for q in self.questions)
            if self.questions else 0
        )

        # old runs have no judge_errors key, so their zeros are marked as unaudited
        self.judge_errors = self.summary.get("judge_errors")
        self.legacy = self.judge_errors is None

        self.answerable = [r for r in self.scored if _stratum(r["id"]) != ABSTENTION_STRATUM]
        self.abstention = [r for r in self.scored if _stratum(r["id"]) == ABSTENTION_STRATUM]

    # metric accessors

    @staticmethod
    def _by_question(records, key):
        out: dict[str, list[float]] = {}
        for r in records:
            v = r["scores"].get(key)
            if v is not None:
                out.setdefault(r["id"], []).append(v)
        return out

    def key_fact_recall(self):
        """primary quality metric, its denominator is fixed by the suite"""
        return self._by_question(self.answerable, "key_fact_recall")

    def correctness(self):
        return self._by_question(self.answerable, "answer_correctness")

    def abstention_quality(self):
        """On stratum E the required 'fact' is that the corpus does not say."""
        return self._by_question(self.abstention, "key_fact_recall")

    def false_abstention(self):
        """Declining a question the corpus does answer. Lower is better."""
        out: dict[str, list[float]] = {}
        for r in self.answerable:
            out.setdefault(r["id"], []).append(1.0 if r.get("abstained") else 0.0)
        return out

    def contradiction(self):
        return self._by_question(self.scored, "contradiction_rate")

    def per_stratum(self, key="key_fact_recall"):
        out: dict[str, list[float]] = {}
        for r in self.scored:
            v = r["scores"].get(key)
            if v is not None:
                out.setdefault(_stratum(r["id"]), []).append(v)
        return {k: _mean(v) for k, v in out.items()}

    def verbosity(self):
        lens = [len(r.get("answer", "")) for r in self.scored]
        claims = [len(r.get("claims", [])) for r in self.scored]
        return _mean(lens), _mean(claims)

    def cost(self):
        econ = self.summary.get("economics") or {}
        return econ.get("cost_usd_mean")

    def latency_p50(self):
        return self.summary.get("latency_p50_ms")

    def missing_data(self) -> int:
        """Metrics that were not recorded because a judge call failed."""
        return sum(len(r.get("judge_errors", [])) for r in self.records)


def discover(suite: str, only: list[str]) -> list[SystemResult]:
    root = OUT_ROOT / suite
    if not root.exists():
        raise SystemExit(f"no results for suite {suite!r} under {root}")
    results = []
    for path in sorted(root.glob("*/report.json")):
        label = path.parent.name
        if only and not any(o in label for o in only):
            continue
        try:
            results.append(SystemResult(label, path))
        except (KeyError, json.JSONDecodeError) as e:
            print(f"  skipping {label}: unreadable report ({e})")
    if not results:
        raise SystemExit("no runs matched")
    return results


def render(results: list[SystemResult], allow_unequal: bool, min_questions: int) -> list[str]:
    lines: list[str] = []
    w = max(len(r.label) for r in results) + 1

    # validity gate
    problems: list[str] = []
    judges = {r.judge_model for r in results}
    hashes = {r.prompt_hash for r in results}
    if len(judges) > 1:
        problems.append(f"different judge models across runs: {', '.join(sorted(judges))} — "
                        f"scores from different judges are not comparable")
    if len(hashes) > 1:
        problems.append(f"different rubric prompt hashes: {', '.join(sorted(hashes))} — "
                        f"the rubric changed between runs")

    usable = []
    for r in results:
        why = []
        if len(r.questions) < min_questions:
            why.append(f"only {len(r.questions)} question(s) attempted")
        if r.errored:
            share = len(r.errored) / max(1, len(r.records))
            if share > 0.1:
                why.append(f"{len(r.errored)}/{len(r.records)} answers failed to be collected")
        if why:
            problems.append(f"{r.label}: EXCLUDED — {'; '.join(why)}")
        else:
            usable.append(r)

    ns = {len(r.questions) * r.repeats for r in usable}
    if len(ns) > 1 and not allow_unequal:
        problems.append(
            f"unequal sample sizes across systems ({sorted(ns)}). Ranking them side by "
            f"side compares a mean of {max(ns)} against a mean of {min(ns)}. Re-run the "
            f"short ones, or pass --allow-unequal-n and say so in the write-up."
        )

    for r in usable:
        if r.legacy:
            problems.append(f"{r.label}: produced before judge outages were separated from "
                            f"verdicts — a 0 in this run may be a failed judge call")
        elif r.missing_data():
            problems.append(f"{r.label}: {r.missing_data()} judge call(s) failed; those "
                            f"metrics are excluded, not zeroed")

    if problems:
        lines += ["", "VALIDITY", "─" * 78]
        lines += [f"  ⚠ {p}" for p in problems]

    if not usable:
        lines += ["", "nothing usable to compare"]
        return lines

    # ── headline ────────────────────────────────────────────────────────────
    lines += ["", "HEADLINE  (answerable strata A–D, F, G; stratum E scored separately)",
              "─" * 78,
              f"  {'system':<{w}} {'n':>4} {'answered':>9} {'key-facts':>20} "
              f"{'correctness':>13} {'contra':>7}"]
    for r in usable:
        kfr = r.key_fact_recall()
        kfr_vals = [x for v in kfr.values() for x in v]
        ci = cluster_bootstrap_ci(kfr)
        ci_s = f" [{ci[0]:.0%}–{ci[1]:.0%}]" if ci else ""
        fa = _mean([x for v in r.false_abstention().values() for x in v])
        corr = _mean([x for v in r.correctness().values() for x in v])
        con = _mean([x for v in r.contradiction().values() for x in v])
        answered = None if fa is None else 1 - fa
        lines.append(
            f"  {r.label:<{w}} {len(r.questions) * r.repeats:>4} {_fmt(answered):>9} "
            f"{_fmt(_mean(kfr_vals)) + ci_s:>20} {_fmt(corr):>13} {_fmt(con):>7}"
        )
    lines += [
        "",
        "  key-facts    share of the facts the suite requires that the answer conveyed.",
        "               Denominator fixed by the suite: the one metric a system cannot",
        "               move by being terse. [95% CI, bootstrapped over questions.]",
        "  answered     share of answerable questions the system did NOT decline.",
        "  correctness  share of the system's OWN claims the source evidence supports,",
        "               over answered questions only. Read it together with `answered`:",
        "               a system that declines the hard half scores well on the easy half.",
        "  contra       share of claims the evidence actively refutes. Hallucination.",
    ]

    # ── abstention ──────────────────────────────────────────────────────────
    lines += ["", "ABSTENTION  (stratum E — the corpus genuinely does not answer these)",
              "─" * 78,
              f"  {'system':<{w}} {'declines correctly':>19} {'falsely declines':>18}"]
    for r in usable:
        aq = _mean([x for v in r.abstention_quality().values() for x in v])
        fa = _mean([x for v in r.false_abstention().values() for x in v])
        lines.append(f"  {r.label:<{w}} {_fmt(aq):>19} {_fmt(fa):>18}")
    lines += ["",
              "  Both matter and they trade off. A system that declines everything scores",
              "  100% on the left and 100% on the right; only the pair is informative."]

    # per stratum
    order = sorted(STRATA)
    lines += ["", "KEY-FACT RECALL BY STRATUM", "─" * 78,
              f"  {'system':<{w}} " + " ".join(f"{STRATA[k][:9]:>10}" for k in order)]
    for r in usable:
        cells = r.per_stratum("key_fact_recall")
        lines.append(f"  {r.label:<{w}} " + " ".join(f"{_fmt(cells.get(k)):>10}" for k in order))

    # ── economics ───────────────────────────────────────────────────────────
    lines += ["", "COST, LATENCY AND VERBOSITY", "─" * 78,
              f"  {'system':<{w}} {'$/query':>10} {'p50 ms':>8} {'chars':>7} {'claims':>7}"]
    for r in usable:
        c = r.cost()
        chars, claims = r.verbosity()
        cost_s = "—" if c is None else ("$0 (unpriced!)" if c == 0 else f"${c:.5f}")
        lines.append(f"  {r.label:<{w}} {cost_s:>10} {r.latency_p50() or 0:>8} "
                     f"{int(chars or 0):>7} {claims or 0:>7.1f}")
    lines += ["",
              "  `chars` and `claims` are here because correctness is a ratio over claims",
              "  the system chose to make. A large gap in `claims` between two systems means",
              "  their correctness figures are not measuring the same thing."]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(prog="eval.analyze",
                                 description="compare finished runs of one suite")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--only", default="", help="comma-separated substrings of run directory names")
    ap.add_argument("--allow-unequal-n", action="store_true",
                    help="compare systems with different sample sizes anyway")
    ap.add_argument("--min-questions", type=int, default=0,
                    help="drop runs that attempted fewer than this many distinct questions "
                         "(default: the largest count seen, i.e. only complete runs)")
    ap.add_argument("--markdown", default="", help="also write the table to this path")
    args = ap.parse_args()

    results = discover(args.suite, [s.strip() for s in args.only.split(",") if s.strip()])
    floor = args.min_questions or max(len(r.questions) for r in results)
    lines = render(results, args.allow_unequal_n, floor)
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        path = Path(args.markdown)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("```\n" + text + "\n```\n")
        print(f"\nwritten → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
