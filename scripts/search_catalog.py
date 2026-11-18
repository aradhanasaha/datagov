"""CLI: search the local catalog, with structured input.

Topic terms only - filter values like a state or a year are passed separately,
because search() never sees a raw sentence.

    py -3.12 -m scripts.search_catalog annual rainfall
    py -3.12 -m scripts.search_catalog rainfall --state "West Bengal"
    py -3.12 -m scripts.search_catalog groundwater level --limit 3
"""

import argparse
import asyncio
import sys
import textwrap

from app.search.service import search
from app.search.types import SearchRequest, SearchResult


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the data.gov.in catalog.")
    parser.add_argument("terms", nargs="+", metavar="TERM", help="topic terms (no filter values)")
    parser.add_argument("--state", default=None, help="rank state-specific datasets higher")
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args(argv)


def _render(result: SearchResult, state: str | None) -> None:
    if result.is_empty:
        dropped = ", ".join(result.terms_dropped) or "your terms"
        print(f"\n  No dataset in the catalog mentions: {dropped}")
        print("  Nothing to relax to. Next step would be a live data.gov.in lookup.\n")
        return

    if result.is_exact:
        print(f"\n  {result.total_matches} datasets match: {' | '.join(result.terms_used)}")
    else:
        asked = " | ".join(result.terms_used + result.terms_dropped)
        print(f"\n  !  No dataset mentions all of: {asked}")
        print(f"     Showing matches for: {' | '.join(result.terms_used)}")
        print(f"     Dropped (too common): {' | '.join(result.terms_dropped)}")
        print(f"     {result.total_matches} results - these may not answer what you asked.")
    if state:
        print(f"     Preferring datasets about: {state}")
    print()

    for i, c in enumerate(result.candidates, 1):
        publisher = ", ".join(c.org[:2]) or "unknown publisher"
        # Titles average 109 characters and 64% exceed 88, with the
        # distinguishing part (district, year, state) often at the END.
        # Truncating made unrelated datasets look like identical duplicates.
        wrapped = textwrap.wrap(c.title, width=96) or [""]
        print(f"  {i}. {wrapped[0]}")
        for line in wrapped[1:]:
            print(f"     {line}")
        period = f"  [{c.coverage}]" if c.coverage else ""
        print(f"     {publisher}{period}")
        cols = [str(f.get("name", "")) for f in c.fields][:6]
        print(f"     columns: {', '.join(cols)}")
        print(
            f"     score {c.score:6.2f}  =  bm25 {c.bm25:5.2f}"
            f"  + confirm {c.confirm_boost:4.2f}"
            f"  + state {c.state_boost:4.2f}"
            f"   | matched: {', '.join(c.matched_terms)}  | id {c.resource_id}"
        )
        print()


async def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    result = await search(
        SearchRequest(topic_terms=args.terms, prefer_state=args.state, limit=args.limit)
    )
    _render(result, args.state)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
