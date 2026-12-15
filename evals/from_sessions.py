"""Turn rated test sessions into an eval set.

    py -3.12 -m evals.from_sessions --out evals/questions_set_b.yaml

THIS IS THE POINT OF COLLECTING SESSIONS.

Set A was written from datasets, so its questions echo the vocabulary of the
datasets they came from and it measures regression rather than capability.
Set B cannot be written that way without the same bias, and writing it by
hand is slow and still only one person's guess at what people ask.

A rating already contains everything an eval question needs:

    a thumbs UP on an answer      = this question SHOULD reach that dataset
    a thumbs DOWN on an answer    = this question should NOT reach that dataset

So the eval set is not authored, it is HARVESTED. Every tester session makes
the measurement sharper, and the questions are real ones that real people
typed, not reconstructions of what someone imagined they would type.

A negative is as useful as a positive: "this answer was wrong" is ground
truth that no dataset-derived set can produce at all.
"""

import argparse
import asyncio
import pathlib
import sys
from collections import defaultdict
from typing import Any

import yaml
from sqlalchemy import text

from app.db.session import session_scope
from app.search.confirm import normalise_phrase

# A question rated by more people is better evidence. Below this it still goes
# into the file, but flagged, so a single person's opinion is visible as such.
WELL_EVIDENCED = 2

_RATED_SQL = text(
    "SELECT f.rating, f.tester, m.resource_id, d.title, "
    "       (SELECT u.content FROM messages u "
    "         WHERE u.session_id = m.session_id AND u.role = 'user' AND u.id < m.id "
    "         ORDER BY u.id DESC LIMIT 1) AS question, "
    "       m.plan->>'standalone_question' AS standalone, "
    "       m.plan->'aggregation'->>'op' AS op, "
    "       m.plan->'aggregation'->>'column' AS column_id, "
    "       m.plan->'filters' AS filters "
    "FROM feedback f "
    "JOIN messages m ON m.id = f.message_id "
    "LEFT JOIN datasets d ON d.resource_id = m.resource_id "
    "WHERE m.resource_id IS NOT NULL "
    "ORDER BY f.created_at"
)


async def collect() -> list[dict[str, Any]]:
    """Group ratings by the question that earned them."""
    async with session_scope() as session:
        rows = (await session.execute(_RATED_SQL)).all()

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    testers: dict[tuple[str, str], set[str]] = defaultdict(set)

    for row in rows:
        question = (row.question or "").strip()
        if not question:
            continue
        key = (normalise_phrase(question), row.resource_id)
        entry = grouped.setdefault(
            key,
            {
                "question": question,
                "resource_id": row.resource_id,
                "title": row.title,
                "up": 0,
                "down": 0,
                "op": row.op,
                "column": row.column_id,
                "filters": row.filters or {},
            },
        )
        entry["up" if row.rating == 1 else "down"] += 1
        if row.tester:
            testers[key].add(row.tester)

    out: list[dict[str, Any]] = []
    for key, entry in grouped.items():
        entry["testers"] = len(testers[key])
        out.append(entry)
    return out


def to_questions(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shape the harvest into the same format `run_eval` reads for set A."""
    questions: list[dict[str, Any]] = []
    for i, e in enumerate(sorted(entries, key=lambda x: -(x["up"] + x["down"])), 1):
        net = e["up"] - e["down"]
        if net == 0:
            # Equally liked and disliked: people disagree, so this is not
            # ground truth. Left out rather than guessed at.
            continue
        q: dict[str, Any] = {
            "id": f"B{i}",
            "question": e["question"],
            "dataset_title": e["title"],
            "votes": {"up": e["up"], "down": e["down"], "testers": e["testers"]},
            "well_evidenced": e["testers"] >= WELL_EVIDENCED,
        }
        if net > 0:
            q["expect_resource_id"] = e["resource_id"]
            if e["op"]:
                q["expect_op"] = e["op"]
            if e["column"]:
                q["expect_column"] = e["column"]
            if e["filters"]:
                q["expect_filters"] = e["filters"]
        else:
            # Ground truth no dataset-derived set can produce: a real person
            # saw this answer and said it was wrong.
            q["reject_resource_id"] = e["resource_id"]
        questions.append(q)
    return questions


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an eval set from rated sessions.")
    parser.add_argument("--out", default="evals/questions_set_b.yaml")
    parser.add_argument(
        "--min-testers",
        type=int,
        default=1,
        help="only include questions rated by at least this many people",
    )
    args = parser.parse_args(argv)

    entries = await collect()
    questions = [q for q in to_questions(entries) if q["votes"]["testers"] >= args.min_testers]

    if not questions:
        print(
            "\n  No rated answers yet.\n"
            "  Run some sessions at / and use the thumbs buttons; every rating\n"
            "  becomes an eval question here.\n"
        )
        return 0

    positives = sum(1 for q in questions if "expect_resource_id" in q)
    document = {
        "set": "B",
        "kind": "harvested-from-sessions",
        "note": (
            "Built from real tester ratings, not written by hand. A thumbs up "
            "is ground truth that a question should reach a dataset; a thumbs "
            "down is ground truth that it should not."
        ),
        "questions": questions,
    }
    path = pathlib.Path(args.out)
    path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )

    print(f"\n  {len(questions)} questions harvested from {len(entries)} rated answers")
    print(f"    {positives} positive (should reach this dataset)")
    print(f"    {len(questions) - positives} negative (should NOT reach it)")
    print(
        f"    {sum(1 for q in questions if q['well_evidenced'])} rated by "
        f"{WELL_EVIDENCED}+ people"
    )
    print(f"  written to {path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
