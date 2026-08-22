"""Loads real public RAG-evaluation benchmarks via the HuggingFace datasets-server REST API (no."""
from __future__ import annotations

import json
import random
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

_DS_ROWS = "https://datasets-server.huggingface.co/rows"


@dataclass
class Passage:
    pid: str
    title: str
    text: str
    sentences: list[str] = field(default_factory=list)
    is_gold: bool = False
    gold_sentences: list[int] = field(default_factory=list)


@dataclass
class EvalCase:
    id: str
    dataset: str          # "squad_v2" | "hotpotqa"
    qtype: str            # "answerable"/"unanswerable" | "bridge"/"comparison"
    level: str            # "" | "easy"/"medium"/"hard"
    question: str
    gold_answers: list[str]
    answerable: bool
    passages: list[Passage]


def _rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    q = urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": split,
        "offset": offset, "length": length,
    })
    req = urllib.request.Request(_DS_ROWS + "?" + q, headers={"User-Agent": "eureka-eval"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return [x["row"] for x in json.load(r)["rows"]]


def _split_sentences(text: str) -> list[str]:
    import re
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def load_squad_v2(n_answerable: int, n_unanswerable: int,
                  distractors: int = 5, seed: int = 13) -> list[EvalCase]:
    rng = random.Random(seed)
    pool: list[dict] = []
    for off in range(0, 600, 100):
        pool.extend(_rows("rajpurkar/squad_v2", "squad_v2", "validation", off, 100))

    answerable = [r for r in pool if r["answers"]["text"]]
    unanswerable = [r for r in pool if not r["answers"]["text"]]
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    contexts = list({r["context"] for r in pool})

    def make(r: dict, idx: int) -> EvalCase:
        gold_ctx = r["context"]
        others = [c for c in contexts if c != gold_ctx]
        rng.shuffle(others)
        distractor_ctx = others[:distractors]
        passages: list[Passage] = []
        gold_answer = r["answers"]["text"][0] if r["answers"]["text"] else ""
        for j, c in enumerate([gold_ctx] + distractor_ctx):
            sents = _split_sentences(c)
            is_gold = (c == gold_ctx)
            gsent = []
            if is_gold and gold_answer:
                gsent = [k for k, s in enumerate(sents) if gold_answer.lower() in s.lower()]
            passages.append(Passage(pid=f"{r['id']}-p{j}", title=r["title"].replace("_", " "),
                                    text=c, sentences=sents, is_gold=is_gold, gold_sentences=gsent))
        rng.shuffle(passages)
        return EvalCase(
            id=f"squad-{r['id'][:8]}-{idx}", dataset="squad_v2",
            qtype="answerable" if r["answers"]["text"] else "unanswerable",
            level="", question=r["question"],
            gold_answers=list(dict.fromkeys(r["answers"]["text"])),
            answerable=bool(r["answers"]["text"]), passages=passages,
        )

    cases = [make(r, i) for i, r in enumerate(answerable[:n_answerable])]
    cases += [make(r, 1000 + i) for i, r in enumerate(unanswerable[:n_unanswerable])]
    return cases


def load_hotpotqa(n: int, seed: int = 13, want_types: tuple[str, ...] = ("bridge", "comparison")) -> list[EvalCase]:
    rng = random.Random(seed)
    pool: list[dict] = []
    for off in range(0, 500, 100):
        pool.extend(_rows("hotpotqa/hotpot_qa", "distractor", "validation", off, 100))
    pool = [r for r in pool if r.get("type") in want_types]
    rng.shuffle(pool)

    cases: list[EvalCase] = []
    for i, r in enumerate(pool[:n]):
        ctx = r["context"]                       # {title:[...], sentences:[[...],[...]]}
        sup = r["supporting_facts"]              # {title:[...], sent_id:[...]}
        gold_by_title: dict[str, list[int]] = {}
        for t, sid in zip(sup["title"], sup["sent_id"]):
            gold_by_title.setdefault(t, []).append(sid)
        passages: list[Passage] = []
        for j, (title, sents) in enumerate(zip(ctx["title"], ctx["sentences"])):
            is_gold = title in gold_by_title
            passages.append(Passage(
                pid=f"{r['id']}-p{j}", title=title, text=" ".join(sents).strip(),
                sentences=[s.strip() for s in sents], is_gold=is_gold,
                gold_sentences=[k for k in gold_by_title.get(title, []) if k < len(sents)],
            ))
        cases.append(EvalCase(
            id=f"hotpot-{r['id'][:8]}", dataset="hotpotqa",
            qtype=r.get("type", "bridge"), level=r.get("level", ""),
            question=r["question"], gold_answers=[r["answer"]],
            answerable=True, passages=passages,
        ))
    return cases


def load_all(squad_ans: int, squad_unans: int, hotpot: int, seed: int = 13) -> list[EvalCase]:
    cases = load_squad_v2(squad_ans, squad_unans, seed=seed) + load_hotpotqa(hotpot, seed=seed)
    return cases
