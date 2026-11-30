"""Feedback on answers, and a placeholder for attributing test sessions.

Revision ID: 0003_feedback
Revises: 0002_sessions_and_logs
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_feedback"
down_revision: str | None = "0002_sessions_and_logs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Nullable placeholder. The login design is not settled, and a nullable
    # text column costs nothing while leaving sessions attributable the moment
    # it is. Deliberately NOT a foreign key to a users table that may never
    # exist in this shape.
    op.add_column("sessions", sa.Column("tester", sa.Text(), nullable=True))
    op.create_index("sessions_tester_idx", "sessions", ["tester"])

    op.create_table(
        "feedback",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "message_id",
            sa.BigInteger(),
            sa.ForeignKey("messages.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("rating", sa.SmallInteger(), nullable=False),
        sa.Column("comment", sa.Text()),
        sa.Column("tester", sa.Text()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        # The PRD's shape: a thumbs up or down, nothing in between.
        sa.CheckConstraint("rating IN (-1, 1)", name="feedback_rating_values"),
        # One verdict per message per tester. Changing your mind UPDATEs;
        # clicking twice does not inflate the signal.
        sa.UniqueConstraint("message_id", "tester", name="feedback_one_per_tester"),
    )
    op.create_index("feedback_message_idx", "feedback", ["message_id"])


def downgrade() -> None:
    op.drop_index("feedback_message_idx", table_name="feedback")
    op.drop_table("feedback")
    op.drop_index("sessions_tester_idx", table_name="sessions")
    op.drop_column("sessions", "tester")
