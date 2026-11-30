"""Recording what a person thought of an answer.

This is the piece that finally closes the learning loop.

A thumbs UP means "this dataset answered my question", which is exactly what a
confirmation is - so it writes a `confirmations` row keyed on the user's
question and bumps `datasets.confirm_count`, the signal the search ranking
already reads. Until now that counter could only grow through the
`fetch_dataset` CLI, where a human picks from a list; in chat the PLANNER
picks, so nothing a chat user did ever taught the system anything.

A thumbs DOWN is recorded but does NOT touch the ranking. Two reasons:
a dislike may be about the prose rather than the dataset, and the two cannot
be told apart from one click; and a decrementing counter can go negative and
be gamed by a single annoyed user. The data is kept so a later, better-
evidenced rule can use it.
"""

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import session_scope
from app.search.confirm import normalise_phrase

logger = logging.getLogger(__name__)


class UnknownMessageError(LookupError):
    """No such message to attach feedback to."""


class NotAnAnswerError(ValueError):
    """Feedback only makes sense on an assistant turn that chose a dataset."""


@dataclass(frozen=True)
class FeedbackResult:
    message_id: int
    rating: int
    resource_id: str | None
    confirmation_recorded: bool
    confirm_count: int | None


_MESSAGE_SQL = text(
    "SELECT m.id, m.role, m.resource_id, m.session_id, "
    "       (SELECT content FROM messages u "
    "         WHERE u.session_id = m.session_id AND u.role = 'user' AND u.id < m.id "
    "         ORDER BY u.id DESC LIMIT 1) AS question "
    "FROM messages m WHERE m.id = :mid"
)

_UPSERT_FEEDBACK = text(
    "INSERT INTO feedback (message_id, rating, comment, tester) "
    "VALUES (:mid, :rating, :comment, :tester) "
    "ON CONFLICT (message_id, tester) DO UPDATE "
    "SET rating = EXCLUDED.rating, comment = EXCLUDED.comment, created_at = now()"
)


async def _record(
    session: AsyncSession,
    message_id: int,
    rating: int,
    comment: str | None,
    tester: str | None,
) -> FeedbackResult:
    row = (await session.execute(_MESSAGE_SQL, {"mid": message_id})).one_or_none()
    if row is None:
        raise UnknownMessageError(f"message {message_id} does not exist")
    if row.role != "assistant":
        raise NotAnAnswerError(f"message {message_id} is a {row.role} turn, not an answer")

    await session.execute(
        _UPSERT_FEEDBACK,
        {"mid": message_id, "rating": rating, "comment": comment, "tester": tester},
    )

    # Only a positive rating teaches the ranking anything, and only when the
    # turn actually chose a dataset.
    if rating != 1 or not row.resource_id or not row.question:
        return FeedbackResult(message_id, rating, row.resource_id, False, None)

    phrase = str(row.question)
    await session.execute(
        text(
            "INSERT INTO confirmations (phrase_key, phrase_raw, resource_id, client_hash) "
            "VALUES (:key, :raw, :rid, :client)"
        ),
        {
            "key": normalise_phrase(phrase),
            "raw": phrase,
            "rid": row.resource_id,
            "client": tester,
        },
    )
    count = (
        await session.execute(
            text(
                "UPDATE datasets SET confirm_count = confirm_count + 1 "
                "WHERE resource_id = :rid RETURNING confirm_count"
            ),
            {"rid": row.resource_id},
        )
    ).scalar_one_or_none()

    logger.info(
        "thumbs up on message %s taught the ranking: %s now at %s confirmations",
        message_id,
        row.resource_id,
        count,
    )
    return FeedbackResult(message_id, rating, row.resource_id, True, count)


async def record_feedback(
    message_id: int,
    rating: int,
    comment: str | None = None,
    tester: str | None = None,
    session: AsyncSession | None = None,
) -> FeedbackResult:
    """Store a rating, and let a positive one feed the search ranking."""
    if rating not in (-1, 1):
        raise ValueError(f"rating must be -1 or 1, got {rating!r}")
    if session is not None:
        return await _record(session, message_id, rating, comment, tester)
    async with session_scope() as owned:
        return await _record(owned, message_id, rating, comment, tester)


async def set_session_tester(session_id: uuid.UUID, tester: str) -> None:
    """Attribute a session to whoever is testing it."""
    async with session_scope() as session:
        await session.execute(
            text("UPDATE sessions SET tester = :tester WHERE id = :sid"),
            {"tester": tester, "sid": str(session_id)},
        )
