"""Re-derive `search_doc` in place, then rebuild everything derived from it.

    py -3.12 -m scripts.reindex_search_doc

WHY THIS EXISTS RATHER THAN A RE-SYNC

`search_doc` is built from the raw /lists record, and the raw records are not
kept - only the row. So a change to `build_search_doc` would normally mean
re-fetching all 325 pages (~13 minutes) to see its effect.

When the change is a pure rewrite of the stored text, it can be applied to the
text directly and the result is identical to what the builder would produce.
That is true of the slash split: it replaces a separator with a space and
touches nothing else.

`search_vec` and `doc_len` are GENERATED columns, so they rebuild themselves
the moment `search_doc` is written. `term_df` and `corpus_stats` are NOT -
they are derived by a pass over the whole table, so they are rebuilt here
explicitly. Leaving them stale is the failure mode this script exists to
prevent: IDF would keep describing a vocabulary the index no longer has.
"""

import asyncio
import sys

from sqlalchemy import text

from app.catalog.sync import _rebuild_corpus_stats, _rebuild_term_df
from app.db.session import session_scope

# The SQL equivalent of search_doc.split_joined, applied to text already stored.
_REWRITE = text(
    "UPDATE datasets SET search_doc = regexp_replace(search_doc, '[/\\\\]+', ' ', 'g') "
    "WHERE search_doc ~ '[/\\\\]'"
)


async def main() -> int:
    async with session_scope() as session:
        before = (
            await session.execute(text("SELECT count(*) FROM term_df"))
        ).scalar_one()

        print("  rewriting search_doc (search_vec and doc_len regenerate with it)...")
        result = await session.execute(_REWRITE)
        rewritten = getattr(result, "rowcount", -1)
        print(f"    {rewritten:,} rows rewritten")

        print("  rebuilding term_df...")
        terms = await _rebuild_term_df(session)
        print("  rebuilding corpus_stats...")
        n_docs, avgdl = await _rebuild_corpus_stats(session)

    print(
        f"\n  {n_docs:,} datasets, avgdl {avgdl:.1f}, "
        f"{terms:,} distinct terms (was {before:,})\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
