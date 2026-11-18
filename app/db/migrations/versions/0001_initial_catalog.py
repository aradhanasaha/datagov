"""Initial catalog schema: datasets, term_df, corpus_stats, confirmations.

Revision ID: 0001_initial_catalog
Revises:
Create Date: 2026-11-18
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_catalog"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Must match app.db.models.TEXT_SEARCH_CONFIG. Baked into generated columns,
# so changing it requires a new migration that rewrites them.
TEXT_SEARCH_CONFIG = "simple"

_SEARCH_VEC = f"to_tsvector('{TEXT_SEARCH_CONFIG}', coalesce(search_doc, ''))"
_DOC_LEN = f"length({_SEARCH_VEC})"


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("resource_id", sa.Text(), primary_key=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column("org", postgresql.ARRAY(sa.Text()), nullable=False, server_default="{}"),
        sa.Column("org_type", sa.Text()),
        sa.Column("sector", postgresql.ARRAY(sa.Text()), nullable=False, server_default="{}"),
        sa.Column("source", sa.Text()),
        sa.Column("fields", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("created_at_src", sa.DateTime(timezone=True)),
        sa.Column("updated_at_src", sa.DateTime(timezone=True)),
        sa.Column("search_doc", sa.Text()),
        sa.Column(
            "search_vec",
            postgresql.TSVECTOR(),
            sa.Computed(_SEARCH_VEC, persisted=True),
        ),
        sa.Column("doc_len", sa.Integer(), sa.Computed(_DOC_LEN, persisted=True)),
        sa.Column("confirm_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "synced_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("datasets_search_vec_gin", "datasets", ["search_vec"], postgresql_using="gin")
    op.create_index("datasets_sector_gin", "datasets", ["sector"], postgresql_using="gin")

    op.create_table(
        "term_df",
        sa.Column("term", sa.Text(), primary_key=True),
        sa.Column("df", sa.Integer(), nullable=False),
    )

    op.create_table(
        "corpus_stats",
        sa.Column("id", sa.Integer(), primary_key=True, server_default="1"),
        sa.Column("n_docs", sa.Integer(), nullable=False),
        sa.Column("avgdl", sa.Numeric(10, 4), nullable=False),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("id = 1", name="corpus_stats_singleton"),
    )

    op.create_table(
        "confirmations",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("phrase_key", sa.Text(), nullable=False),
        sa.Column("phrase_raw", sa.Text(), nullable=False),
        sa.Column(
            "resource_id",
            sa.Text(),
            sa.ForeignKey("datasets.resource_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("client_hash", sa.Text()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("confirmations_phrase_key_idx", "confirmations", ["phrase_key"])
    op.create_index("confirmations_resource_id_idx", "confirmations", ["resource_id"])


def downgrade() -> None:
    op.drop_table("confirmations")
    op.drop_table("corpus_stats")
    op.drop_table("term_df")
    op.drop_index("datasets_sector_gin", table_name="datasets")
    op.drop_index("datasets_search_vec_gin", table_name="datasets")
    op.drop_table("datasets")
