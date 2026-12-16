"""Run an eval set and report where the pipeline actually fails.

    py -3.12 -m evals.run_eval --dry-run              # costs nothing
    py -3.12 -m evals.run_eval --stage plan           # 1 LLM call per question
    py -3.12 -m evals.run_eval --stage full           # 2 LLM calls per question
    py -3.12 -m evals.run_eval --compare evals/results/<earlier>.json

WHY THE STAGES ARE SEPARATED

A single "accuracy" number cannot tell you whether search failed to surface
the right dataset or the planner was shown it and chose otherwise. Those have
completely different fixes, so the runner measures them separately:

    retrieval hit   the expected dataset was among the candidates at all
    dataset correct the planner then chose it

A low retrieval hit rate is a search problem. A high retrieval hit rate with
low dataset accuracy is a prompt problem.

Results are written to evals/results/<timestamp>.json so runs can be compared
rather than remembered.
"""

import argparse
import asyncio
import json
import pathlib
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import yaml

from app.compute.service import compute
from app.config import get_settings
from app.db.session import session_scope
from app.llm.answerer import write_answer
from app.llm.planner import dry_run, plan_query
from app.llm.types import PlannerError
from app.ogd_client.fetch import fetch_rows
from app.ogd_client.validate import load_schema
from app.orchestrator.service import search_terms
from app.search.service import search
from app.search.types import SearchRequest

EVALS = pathlib.Path(__file__).parent
RESULTS = EVALS / "results"

# The PRD's targets, reported against so a run says pass or fail rather than
# leaving the reader to remember the numbers.
TARGETS = {"dataset_accuracy": 0.80, "plan_validity": 0.95, "faithfulness": 1.00}


@dataclass
class Outcome:
    id: str
    question: str
    expected_resource_id: str
    # Set only for harvested negatives: a real person said this answer was
    # wrong, so reaching this dataset again is a failure.
    rejected_resource_id: str | None = None
    avoided_rejected: bool = False
    # Did search surface the right dataset at all?
    retrieval_hit: bool = False
    retrieval_rank: int | None = None
    below_floor: bool = False
    # Did the planner then choose it?
    action: str = ""
    planned_resource_id: str | None = None
    dataset_correct: bool = False
    op: str | None = None
    op_correct: bool = False
    column: str | None = None
    column_correct: bool = False
    filters: dict[str, str] = field(default_factory=dict)
    filters_correct: bool = False
    answer_verified: bool | None = None
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    error: str | None = None


def load_set(path: pathlib.Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _filters_match(expected: dict[str, str], actual: dict[str, str]) -> bool:
    """Every expected filter must be present, case-insensitively on values.

    Extra filters are tolerated: naming the commodity as well as the state is
    not wrong. A MISSING one is - that is the failure already measured on
    follow-ups, where the state filter was dropped and an all-India average
    was reported as one state's.
    """
    if not expected:
        return True
    lowered = {k: str(v).casefold() for k, v in actual.items()}
    return all(lowered.get(k, "") == str(v).casefold() for k, v in expected.items())


async def run_one(q: dict[str, Any], stage: str) -> Outcome:
    expected = str(q.get("expect_resource_id") or "")
    rejected = q.get("reject_resource_id")
    out = Outcome(
        id=str(q["id"]),
        question=str(q["question"]),
        expected_resource_id=expected,
        rejected_resource_id=str(rejected) if rejected else None,
    )
    started = time.monotonic()

    try:
        result = await search(
            SearchRequest(
                topic_terms=search_terms(out.question),
                limit=get_settings().planner_max_candidates,
            )
        )
        out.below_floor = result.below_floor
        ids = [c.resource_id for c in result.candidates]
        if expected in ids:
            out.retrieval_hit = True
            out.retrieval_rank = ids.index(expected) + 1

        # Below the floor the orchestrator refuses to plan, so the runner
        # must too - otherwise it measures a path production never takes.
        if not result.is_answerable:
            out.action = "out_of_scope"
            out.latency_ms = int((time.monotonic() - started) * 1000)
            return out

        plan = await plan_query(out.question, result.candidates)
        out.action = plan.action
        out.planned_resource_id = plan.resource_id
        out.tokens_in += plan.usage.input_tokens
        out.tokens_out += plan.usage.output_tokens
        out.dataset_correct = bool(expected) and plan.resource_id == expected
        if out.rejected_resource_id:
            # Avoiding the rejected dataset IS the pass condition here.
            out.avoided_rejected = plan.resource_id != out.rejected_resource_id
            out.dataset_correct = out.avoided_rejected
        out.filters = dict(plan.filters)
        out.filters_correct = _filters_match(q.get("expect_filters") or {}, plan.filters)
        if plan.aggregation:
            out.op = plan.aggregation.op
            out.column = plan.aggregation.column
            out.op_correct = plan.aggregation.op == q.get("expect_op")
            out.column_correct = plan.aggregation.column == q.get("expect_column")

        if stage == "full" and plan.is_actionable and plan.aggregation:
            assert plan.resource_id
            async with session_scope() as session:
                schema = await load_schema(session, plan.resource_id)
            fetched = await fetch_rows(
                plan.resource_id, filters=plan.filters, max_rows=2000, schema=schema
            )
            computed = compute(fetched.rows, schema, plan.aggregation)
            answer = await write_answer(
                plan.standalone_question or out.question,
                computed,
                plan.resource_id,
                schema.title,
                rows_available=fetched.total_available,
                truncated=fetched.truncated,
            )
            out.answer_verified = answer.is_verified
            out.tokens_in += answer.usage.input_tokens
            out.tokens_out += answer.usage.output_tokens

    except PlannerError as exc:
        out.error = f"planner rejected its own output: {exc}"
    except Exception as exc:  # noqa: BLE001 - an eval records failures, never dies
        out.error = f"{type(exc).__name__}: {exc}"

    out.latency_ms = int((time.monotonic() - started) * 1000)
    return out


def summarise(outcomes: list[Outcome], stage: str) -> dict[str, Any]:
    n = len(outcomes) or 1
    latencies = sorted(o.latency_ms for o in outcomes)
    answered = [o for o in outcomes if o.answer_verified is not None]

    def pct(predicate: Any) -> float:
        return round(sum(1 for o in outcomes if predicate(o)) / n, 3)

    summary: dict[str, Any] = {
        "questions": len(outcomes),
        "stage": stage,
        # Separated on purpose: these have different fixes.
        "retrieval_hit": pct(lambda o: o.retrieval_hit),
        "dataset_accuracy": pct(lambda o: o.dataset_correct),
        "plan_validity": pct(lambda o: o.action == "query" and not o.error),
        "op_correct": pct(lambda o: o.op_correct),
        "column_correct": pct(lambda o: o.column_correct),
        "filters_correct": pct(lambda o: o.filters_correct),
        "clarified": pct(lambda o: o.action == "clarify"),
        "out_of_scope": pct(lambda o: o.action == "out_of_scope"),
        "below_floor": pct(lambda o: o.below_floor),
        "errors": pct(lambda o: bool(o.error)),
        "latency_p50_ms": latencies[len(latencies) // 2] if latencies else 0,
        "latency_p95_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
        if latencies
        else 0,
        "tokens_in": sum(o.tokens_in for o in outcomes),
        "tokens_out": sum(o.tokens_out for o in outcomes),
        "tokens_per_question": round(sum(o.tokens_in + o.tokens_out for o in outcomes) / n),
    }
    negatives = [o for o in outcomes if o.rejected_resource_id]
    if negatives:
        summary["negatives"] = len(negatives)
        summary["avoided_rejected"] = round(
            sum(1 for o in negatives if o.avoided_rejected) / len(negatives), 3
        )

    if answered:
        summary["faithfulness"] = round(
            sum(1 for o in answered if o.answer_verified) / len(answered), 3
        )
    return summary


def report(summary: dict[str, Any], outcomes: list[Outcome]) -> None:
    print(f"\n{'=' * 72}\n  {summary['questions']} questions, stage={summary['stage']}\n")

    print("  RETRIEVAL vs PLANNING  (different failures, different fixes)")
    print(f"    expected dataset was offered   {summary['retrieval_hit']:.0%}")
    print(f"    planner then chose it          {summary['dataset_accuracy']:.0%}")
    offered = [o for o in outcomes if o.retrieval_hit]
    if offered:
        chose = sum(1 for o in offered if o.dataset_correct) / len(offered)
        print(f"    ...of those offered, chosen    {chose:.0%}")

    print("\n  PLAN DETAIL")
    for label, key in [
        ("operation", "op_correct"),
        ("column", "column_correct"),
        ("filters", "filters_correct"),
    ]:
        print(f"    {label:28} {summary[key]:.0%}")

    print("\n  OUTCOMES")
    for label, key in [
        ("actionable plan", "plan_validity"),
        ("asked to clarify", "clarified"),
        ("said out of scope", "out_of_scope"),
        ("below coverage floor", "below_floor"),
        ("errored", "errors"),
    ]:
        print(f"    {label:28} {summary[key]:.0%}")

    if "avoided_rejected" in summary:
        # Ground truth no dataset-derived set can produce: a real person saw
        # this answer and said it was wrong.
        print(f"\n  HARVESTED NEGATIVES ({summary['negatives']})")
        print(f"    avoided the rejected dataset  {summary['avoided_rejected']:.0%}")

    if "faithfulness" in summary:
        print(f"\n  ANSWERS\n    faithfulness pass          {summary['faithfulness']:.0%}")
    else:
        # Say what was NOT measured. A plan-stage run makes no answerer call,
        # and that silence once hid a 400 that broke every answer in the
        # running app while retrieval and planning reported healthy numbers.
        print("\n  ANSWERS\n    not measured               --stage plan makes no answerer call")

    print(
        f"\n  COST & SPEED\n    latency p50 / p95          "
        f"{summary['latency_p50_ms']:,} / {summary['latency_p95_ms']:,} ms"
    )
    print(
        f"    tokens in / out            {summary['tokens_in']:,} / {summary['tokens_out']:,}"
        f"  ({summary['tokens_per_question']:,} per question)"
    )

    print("\n  AGAINST THE PRD'S TARGETS")
    for metric, target in TARGETS.items():
        if metric in summary:
            got = summary[metric]
            print(
                f"    {metric:28} {got:.0%}  target {target:.0%}  "
                f"{'PASS' if got >= target else 'FAIL'}"
            )

    failures = [o for o in outcomes if not o.dataset_correct]
    if failures:
        print(f"\n  FAILURES ({len(failures)})")
        for o in failures:
            why = (
                "search never offered it"
                if not o.retrieval_hit
                else f"offered at rank {o.retrieval_rank}, planner said {o.action}"
            )
            print(f"    {o.id:4} {o.question[:46]:46} {why}")
            if o.error:
                print(f"         {o.error[:92]}")
    print()


def compare(current: dict[str, Any], previous_path: pathlib.Path) -> None:
    previous = json.loads(previous_path.read_text(encoding="utf-8"))["summary"]
    print(f"  CHANGE SINCE {previous_path.name}")
    for key in ("retrieval_hit", "dataset_accuracy", "plan_validity", "filters_correct"):
        if key in previous and key in current:
            delta = current[key] - previous[key]
            arrow = "+" if delta > 0 else ""
            print(f"    {key:28} {previous[key]:.0%} -> {current[key]:.0%}  ({arrow}{delta:.0%})")
    print()


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an eval set.")
    parser.add_argument("--set", default=str(EVALS / "questions_set_a.yaml"))
    parser.add_argument("--stage", choices=["plan", "full"], default="plan")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N")
    parser.add_argument("--dry-run", action="store_true", help="estimate cost, call nothing")
    parser.add_argument("--compare", default=None, metavar="RESULTS.json")
    args = parser.parse_args(argv)

    data = load_set(pathlib.Path(args.set))
    questions = data["questions"][: args.limit]

    if args.dry_run:
        total = 0
        for q in questions:
            result = await search(
                SearchRequest(
                    topic_terms=search_terms(q["question"]),
                    limit=get_settings().planner_max_candidates,
                )
            )
            total += dry_run(q["question"], result.candidates)
        calls = len(questions) * (2 if args.stage == "full" else 1)
        print(f"\n  {len(questions)} questions, stage={args.stage}")
        print(f"  planner input ~{total:,} tokens across {len(questions)} prompts")
        print(f"  {calls} LLM calls would be made. Nothing was called.\n")
        return 0

    outcomes = [await run_one(q, args.stage) for q in questions]
    summary = summarise(outcomes, args.stage)
    report(summary, outcomes)

    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS / f"{data.get('set', 'set')}-{args.stage}-{stamp}.json"
    path.write_text(
        json.dumps(
            {"set": data.get("set"), "summary": summary, "outcomes": [asdict(o) for o in outcomes]},
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"  written to {path}\n")

    if args.compare:
        compare(summary, pathlib.Path(args.compare))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
