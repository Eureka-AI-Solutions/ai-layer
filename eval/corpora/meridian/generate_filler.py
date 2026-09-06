"""
pads the meridian corpus with deterministic distractor docs up to --target-tokens

answer docs stay fixed, filler reuses meridian names and vendors but never touches a suite fact
same --target-tokens always gives the same output

    python eval/corpora/meridian/generate_filler.py --target-tokens 200000
    python eval/corpora/meridian/generate_filler.py --target-tokens 2000000 --out ../meridian-2m
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent / "docs"

# ~4 chars per token, fine for sizing
CHARS_PER_TOKEN = 4

PEOPLE = [
    "Ana Ruiz", "Tomas Weiss", "Joonas Virtanen", "Priya Raghunathan",
    "Marek Dobrowolski", "Sofia Almeida", "Nadia Berensen", "Rafael Okonjo",
    "Ingrid Solheim", "Petra Lindqvist", "Henrik Vasa", "Lena Osei",
    "Bartosz Nowicki", "Clara Wendt", "Nils Haugen", "Rosa Ferreira",
]
SERVICES = ["Tallow", "Skiff", "Kestrel Control Plane", "the ingest pipeline"]
FACILITIES = ["Hamburg", "Poznań", "Málaga"]
CUSTOMERS = [
    "Halden Freight", "Sagres Distribuição", "Nordvest Logistikk",
    "Bräuer Kühltransport", "Rinnehalt Oy",
]
COMPONENTS = [
    "the route solver", "the tariff cache", "the pallet scanner adapter",
    "the label printer queue", "the inbound reconciliation job",
    "the customer webhook dispatcher", "the telemetry partitioner",
]

SPRINT_TOPICS = [
    "reduce p99 latency on route generation",
    "migrate the tariff cache off the deprecated client",
    "add idempotency keys to the webhook dispatcher",
    "backfill missing pallet dimensions from the 2025 import",
    "split the reconciliation job into per-facility workers",
    "replace the hand-rolled retry loop with the shared library",
    "instrument the label printer queue depth",
    "reduce cold-start time on the ingest workers",
]

MEETING_TOPICS = [
    "quarterly capacity review",
    "customer escalation review",
    "release readiness",
    "vendor performance review",
    "facility throughput review",
    "architecture guild",
]


def _sprint_report(rng: random.Random, n: int) -> tuple[str, str]:
    team = rng.choice(["Platform", "Data", "Field Systems", "Integrations"])
    goal = rng.choice(SPRINT_TOPICS)
    lines = [
        f"# Sprint Report — {team}, Sprint {n}",
        "",
        f"Facilitator: {rng.choice(PEOPLE)}",
        f"Sprint goal: {goal}.",
        "",
        "## Completed",
        "",
    ]
    for _ in range(rng.randint(4, 9)):
        lines.append(
            f"- {rng.choice(COMPONENTS).capitalize()} — "
            f"{rng.choice(['refactored', 'instrumented', 'tested', 'documented', 'profiled'])} "
            f"by {rng.choice(PEOPLE)}. "
            f"{rng.choice(['No behaviour change.', 'Behind a feature flag.', 'Rolled out to one facility first.', 'Reviewed by two engineers.'])}"
        )
    lines += ["", "## Carried over", ""]
    for _ in range(rng.randint(2, 5)):
        lines.append(
            f"- {rng.choice(COMPONENTS).capitalize()} work blocked on "
            f"{rng.choice(['review capacity', 'a dependency upgrade', 'facility access', 'customer sign-off'])}."
        )
    lines += [
        "",
        "## Notes",
        "",
        f"Throughput at {rng.choice(FACILITIES)} was steady through the sprint. "
        f"{rng.choice(SERVICES)} required no unplanned intervention. "
        f"The team discussed {rng.choice(SPRINT_TOPICS)} for a future sprint but did not commit to it.",
        "",
        f"Next sprint planning is scheduled with {rng.choice(PEOPLE)} facilitating.",
        "",
    ]
    return f"sprint-report-{n:04d}.md", "\n".join(lines)


def _meeting_minutes(rng: random.Random, n: int) -> tuple[str, str]:
    topic = rng.choice(MEETING_TOPICS)
    attendees = rng.sample(PEOPLE, rng.randint(4, 7))
    lines = [
        f"# Meeting Minutes — {topic.title()} #{n}",
        "",
        f"Chair: {attendees[0]}",
        f"Attendees: {', '.join(attendees)}",
        f"Apologies: {rng.choice(PEOPLE)}",
        "",
        "## Discussion",
        "",
    ]
    for _ in range(rng.randint(4, 8)):
        lines.append(
            f"- {rng.choice(attendees)} raised {rng.choice(COMPONENTS)} in the context of "
            f"{rng.choice(SERVICES)}. "
            f"{rng.choice(['Discussion deferred to the next session.', 'Agreed to gather data first.', 'No decision taken.', 'Owner assigned informally.', 'Referred to the architecture guild.'])}"
        )
    lines += ["", "## Actions", ""]
    for _ in range(rng.randint(2, 5)):
        lines.append(
            f"- {rng.choice(attendees)} to review {rng.choice(COMPONENTS)} and report back."
        )
    lines += [
        "",
        "## Any other business",
        "",
        f"{rng.choice(attendees)} noted that {rng.choice(CUSTOMERS)} had asked about "
        f"{rng.choice(['reporting granularity', 'onboarding timelines', 'integration testing support', 'invoice formatting'])}. "
        f"Commercial to follow up outside this meeting.",
        "",
    ]
    return f"minutes-{topic.replace(' ', '-')}-{n:04d}.md", "\n".join(lines)


def _ticket_export(rng: random.Random, n: int) -> tuple[str, str]:
    lines = [
        f"# Support Ticket Export — Batch {n:04d}",
        "",
        "| Ticket | Customer | Component | Status | Owner |",
        "|---|---|---|---|---|",
    ]
    for i in range(rng.randint(18, 40)):
        lines.append(
            f"| MER-{n:04d}-{i:03d} | {rng.choice(CUSTOMERS)} | "
            f"{rng.choice(COMPONENTS)} | "
            f"{rng.choice(['Resolved', 'Resolved', 'Resolved', 'Closed — no fault found', 'Closed — duplicate'])} | "
            f"{rng.choice(PEOPLE)} |"
        )
    lines += [
        "",
        "## Summary",
        "",
        f"All tickets in this batch were resolved within the standard response window. "
        f"No ticket in this batch was escalated to an incident. "
        f"The most frequently reported component was {rng.choice(COMPONENTS)}.",
        "",
    ]
    return f"tickets-batch-{n:04d}.md", "\n".join(lines)


GENERATORS = [_sprint_report, _meeting_minutes, _ticket_export]


def build(target_tokens: int, out_dir: Path, seed: int = 20260824) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    core_chars = 0
    for src in sorted(CORE_DIR.glob("*.md")):
        body = src.read_text(encoding="utf-8")
        (out_dir / src.name).write_text(body, encoding="utf-8")
        core_chars += len(body)

    target_chars = target_tokens * CHARS_PER_TOKEN
    if core_chars >= target_chars:
        print(
            f"core corpus is already {core_chars // CHARS_PER_TOKEN:,} tokens, "
            f"at or above the {target_tokens:,} target — no filler written"
        )
        return

    written = core_chars
    n = 0
    while written < target_chars:
        n += 1
        name, body = GENERATORS[n % len(GENERATORS)](rng, n)
        (out_dir / name).write_text(body, encoding="utf-8")
        written += len(body)

    print(
        f"{out_dir}: {len(list(out_dir.glob('*.md')))} files, "
        f"{written:,} chars ≈ {written // CHARS_PER_TOKEN:,} tokens "
        f"({n} distractors + 11 answer-bearing)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-tokens", type=int, required=True,
                    help="approximate corpus size to build, e.g. 50000, 200000, 2000000")
    ap.add_argument("--out", default="",
                    help="output directory (default: ../meridian-<size> beside this corpus)")
    ap.add_argument("--seed", type=int, default=20260824)
    args = ap.parse_args()

    if args.out:
        out = Path(args.out)
    else:
        label = f"{args.target_tokens // 1000}k" if args.target_tokens < 1_000_000 \
            else f"{args.target_tokens // 1_000_000}m"
        out = Path(__file__).resolve().parent.parent / f"meridian-{label}" / "docs"

    build(args.target_tokens, out, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
