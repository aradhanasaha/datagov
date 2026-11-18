"""CLI: search the catalog, pick a dataset, record the pick, download rows.

    py -3.12 -m scripts.fetch_dataset mandi price --pick 1 --max-rows 20
    py -3.12 -m scripts.fetch_dataset rainfall --state "West Bengal"
    py -3.12 -m scripts.fetch_dataset mandi price --pick 1 \
        --filter state=Punjab --out punjab.csv

Topic terms only. Filter VALUES go in --filter and --state, never in the
search terms, because catalog metadata does not contain them.
"""

import argparse
import asyncio
import csv
import sys
import textwrap

from app.db.session import session_scope
from app.ogd_client.fetch import fetch_rows
from app.ogd_client.validate import InvalidColumnError, load_schema
from app.search.confirm import record_confirmation
from app.search.service import search
from app.search.types import Candidate, SearchRequest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Search, select and download a dataset.")
    p.add_argument("terms", nargs="+", metavar="TERM", help="topic terms (no filter values)")
    p.add_argument("--state", default=None, help="rank state-specific datasets higher")
    p.add_argument("--limit", type=int, default=5, help="candidates to show")
    p.add_argument("--pick", type=int, default=None, help="choose candidate N without prompting")
    p.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="COLUMN=VALUE",
        help="server-side row filter; repeatable",
    )
    p.add_argument("--max-rows", type=int, default=200)
    p.add_argument("--out", default=None, metavar="FILE.csv")
    p.add_argument("--no-confirm", action="store_true", help="do not record the pick")
    return p.parse_args(argv)


def _parse_filters(pairs: list[str]) -> dict[str, str]:
    filters: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--filter needs COLUMN=VALUE, got: {pair}")
        column, value = pair.split("=", 1)
        filters[column.strip()] = value.strip()
    return filters


def _show(candidates: list[Candidate]) -> None:
    for i, c in enumerate(candidates, 1):
        wrapped = textwrap.wrap(c.title, width=92) or [""]
        period = f"  [{c.coverage}]" if c.coverage else ""
        print(f"\n  {i}. {wrapped[0]}")
        for line in wrapped[1:]:
            print(f"     {line}")
        print(f"     {', '.join(c.org[:2]) or 'unknown publisher'}{period}")
        print(f"     score {c.score:.2f}  |  {c.resource_id}")


def _preview(result, limit: int = 10) -> None:  # type: ignore[no-untyped-def]
    if not result.rows:
        print("\n  No rows returned.")
        print("  The filters are valid columns, so this is a genuine empty result,")
        print("  not a mistyped column name.\n")
        return
    cols = result.columns[:6]
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in result.rows[:limit])) for c in cols}
    print("\n  " + "  ".join(c.ljust(widths[c]) for c in cols))
    print("  " + "  ".join("-" * widths[c] for c in cols))
    for row in result.rows[:limit]:
        print("  " + "  ".join(str(row.get(c, "")).ljust(widths[c]) for c in cols))
    if result.rows_fetched > limit:
        print(f"  ... {result.rows_fetched - limit:,} more rows")


async def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    filters = _parse_filters(args.filter)
    phrase = " ".join(args.terms)

    result = await search(
        SearchRequest(topic_terms=args.terms, prefer_state=args.state, limit=args.limit)
    )
    if result.is_empty:
        print(f"\n  No dataset in the catalog mentions: {', '.join(result.terms_dropped)}\n")
        return 1
    if not result.is_exact:
        print(f"\n  !  Dropped (too common): {' | '.join(result.terms_dropped)}")
        print(f"     Showing matches for: {' | '.join(result.terms_used)}")
    print(f"\n  {result.total_matches} datasets match: {' | '.join(result.terms_used)}")
    _show(result.candidates)

    if args.pick is None:
        try:
            choice = int(input("\n  Pick a dataset [1]: ") or "1")
        except (EOFError, ValueError):
            print("\n  No selection made.")
            return 1
    else:
        choice = args.pick
    if not 1 <= choice <= len(result.candidates):
        print(f"\n  {choice} is not one of the {len(result.candidates)} candidates.")
        return 1

    chosen = result.candidates[choice - 1]
    print(f"\n  Selected: {chosen.title[:88]}")

    async with session_scope() as session:
        schema = await load_schema(session, chosen.resource_id)

    if filters:
        print(f"  Filters: {filters}")
    try:
        fetched = await fetch_rows(
            chosen.resource_id, filters=filters, max_rows=args.max_rows, schema=schema
        )
    except InvalidColumnError as exc:
        print(f"\n  Rejected before calling data.gov.in:\n\n{exc}\n")
        return 1

    if not args.no_confirm:
        key = await record_confirmation(phrase, chosen.resource_id)
        print(f"  Confirmation recorded under phrase key: {key!r}")

    print(
        f"\n  Fetched {fetched.rows_fetched:,} of {fetched.total_available:,} rows"
        f" in {fetched.pages} page(s)" + ("  (truncated)" if fetched.truncated else "")
    )
    _preview(fetched)

    if args.out and fetched.rows:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fetched.columns)
            writer.writeheader()
            writer.writerows(fetched.rows)
        print(f"\n  Wrote {fetched.rows_fetched:,} rows to {args.out}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
