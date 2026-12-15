"""Switch the search index from `simple` to `english` so words stem.

Revision ID: 0004_english_stemming
Revises: 0003_feedback
Create Date: 2026-12-15

`simple` was chosen to protect Indian place names from being mangled. That
reason was wrong: stemming is applied to the query AND the document, so
"Puducherry" becomes "puducherri" on both sides and still matches itself.

What `simple` cost, measured against the eval set:

    murdered  vs "Mode of Murder"       simple=false   english=TRUE
    crimes    vs "Crime against ..."    simple=false   english=TRUE
    buildings vs "Building Position"    simple=false   english=TRUE

No data is re-fetched. `search_doc` is a stored column, so dropping and
re-adding the generated columns recomputes them from what is already there;
only `term_df` and `corpus_stats`, which derive from the index, must be
rebuilt afterwards (the sync CLI does that, or see the note below).
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004_english_stemming"
down_revision: str | None = "0003_feedback"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _rebuild(config: str) -> None:
    """Re-create the generated columns and their index under `config`.

    A generated column's expression cannot be altered in place, so the column
    is dropped and re-added. The GIN index goes with it and comes back after.
    """
    op.execute("DROP INDEX IF EXISTS datasets_search_vec_gin")
    op.execute("ALTER TABLE datasets DROP COLUMN IF EXISTS search_vec")
    op.execute("ALTER TABLE datasets DROP COLUMN IF EXISTS doc_len")
    op.execute(
        f"ALTER TABLE datasets ADD COLUMN search_vec tsvector "
        f"GENERATED ALWAYS AS (to_tsvector('{config}', coalesce(search_doc, ''))) STORED"
    )
    op.execute(
        f"ALTER TABLE datasets ADD COLUMN doc_len integer "
        f"GENERATED ALWAYS AS (length(to_tsvector('{config}', coalesce(search_doc, '')))) STORED"
    )
    op.execute("CREATE INDEX datasets_search_vec_gin ON datasets USING gin (search_vec)")

    # term_df and corpus_stats are derived from the index, so they are now
    # stale in a way nothing would notice: BM25 would weight terms by the
    # OLD lexemes while matching on the new ones.
    op.execute("DELETE FROM term_df")
    op.execute(
        "INSERT INTO term_df (term, df) "
        "SELECT word, ndoc FROM ts_stat('SELECT search_vec FROM datasets')"
    )
    op.execute(
        "INSERT INTO corpus_stats (id, n_docs, avgdl) "
        "SELECT 1, count(*), coalesce(avg(doc_len), 0) FROM datasets "
        "ON CONFLICT (id) DO UPDATE SET n_docs = EXCLUDED.n_docs, "
        "avgdl = EXCLUDED.avgdl, computed_at = now()"
    )


def upgrade() -> None:
    _rebuild("english")


def downgrade() -> None:
    _rebuild("simple")
