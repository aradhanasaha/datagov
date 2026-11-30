"""CLI: ask a question, then keep asking in the same conversation.

    py -3.12 -m scripts.ask "average modal price of onion in Maharashtra"
    py -3.12 -m scripts.ask            # interactive, follow-ups keep context

Each turn costs two LLM calls.
"""

import argparse
import asyncio
import sys
import textwrap
import uuid

from app.orchestrator.service import answer_question
from app.orchestrator.types import TurnResult


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ask a question about Indian public data.")
    p.add_argument("question", nargs="*", help="the question; omit for interactive mode")
    p.add_argument("--session", default=None, help="continue an existing session id")
    p.add_argument("--rows", type=int, default=8, help="table rows to print")
    return p.parse_args(argv)


def _render(turn: TurnResult, max_rows: int) -> None:
    print()
    if turn.type == "error":
        print(f"  error: {turn.error}")
    elif turn.type == "clarification" and turn.clarification:
        print(f"  {turn.clarification.question}")
        for i, option in enumerate(turn.clarification.options, 1):
            print(f"    {i}. {option}")
    else:
        for line in textwrap.wrap(turn.answer or "", width=90):
            print(f"  {line}")

    if turn.table:
        columns = list(turn.table[0])[:5]
        widths = {
            c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in turn.table[:max_rows]))
            for c in columns
        }
        print()
        print("  " + "  ".join(str(c).ljust(widths[c]) for c in columns))
        print("  " + "  ".join("-" * widths[c] for c in columns))
        for row in turn.table[:max_rows]:
            print("  " + "  ".join(str(row.get(c, "")).ljust(widths[c]) for c in columns))
        if len(turn.table) > max_rows:
            print(f"  ... {len(turn.table) - max_rows} more rows")

    if turn.coverage:
        print(f"\n  {turn.coverage}")
    for s in turn.sources:
        print(f"  source: {s.title[:70]}\n          {s.url}")
    if turn.figures:
        exact = ", ".join(f"{f.display} = {f.exact!r}" for f in turn.figures[:3])
        print(f"  exact:  {exact}")

    flags = []
    if turn.type == "answer" and not turn.answer_verified:
        flags.append("UNVERIFIED - templated fallback used")
    if turn.truncated_table:
        flags.append("table truncated")
    if flags:
        print(f"  ! {'; '.join(flags)}")
    print(
        f"\n  [{turn.latency_ms:,} ms | {turn.usage} | {turn.rows_fetched:,} rows "
        f"| session {turn.session_id}]"
    )


async def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    session = uuid.UUID(args.session) if args.session else None

    if args.question:
        turn = await answer_question(" ".join(args.question), session_id=session)
        _render(turn, args.rows)
        return 0 if turn.type != "error" else 1

    print("Ask a question. Follow-ups keep context. Ctrl-C or blank line to stop.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        turn = await answer_question(question, session_id=session)
        session = turn.session_id
        _render(turn, args.rows)


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
