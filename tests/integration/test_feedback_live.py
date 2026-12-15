"""Feedback against the seeded test database.

These write, so every one runs inside `rollback_session` and leaves nothing
behind. No model is called: feedback needs none.
"""

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.feedback.service import (
    NotAnAnswerError,
    UnknownMessageError,
    record_feedback,
)
from app.search.confirm import normalise_phrase

pytestmark = pytest.mark.integration

MANDI = "9ef84268-d588-465a-a308-a864a43d0070"
QUESTION = "what is the average mandi price in Maharashtra"


async def _conversation(session: AsyncSession, resource_id: str | None = MANDI) -> int:
    """Create a session with a user question and an assistant answer."""
    sid = (
        await session.execute(text("INSERT INTO sessions DEFAULT VALUES RETURNING id"))
    ).scalar_one()
    await session.execute(
        text("INSERT INTO messages (session_id, role, content) " "VALUES (:sid, 'user', :q)"),
        {"sid": str(sid), "q": QUESTION},
    )
    return int(
        (
            await session.execute(
                text(
                    "INSERT INTO messages (session_id, role, content, resource_id) "
                    "VALUES (:sid, 'assistant', 'The average is 3,084.99.', :rid) "
                    "RETURNING id"
                ),
                {"sid": str(sid), "rid": resource_id},
            )
        ).scalar_one()
    )


async def _confirm_count(session: AsyncSession) -> int:
    return int(
        (
            await session.execute(
                text("SELECT confirm_count FROM datasets WHERE resource_id = :r"),
                {"r": MANDI},
            )
        ).scalar_one()
    )


# --- a thumbs up teaches the ranking ---------------------------------------


async def test_a_thumbs_up_becomes_a_confirmation(rollback_session: AsyncSession) -> None:
    """The whole point: in chat the PLANNER picks the dataset, so nothing a
    user did ever fed confirm_count. A thumbs up is that missing signal."""
    before = await _confirm_count(rollback_session)
    message_id = await _conversation(rollback_session)

    result = await record_feedback(message_id, 1, tester="aradhana", session=rollback_session)

    assert result.confirmation_recorded
    assert result.resource_id == MANDI
    assert await _confirm_count(rollback_session) == before + 1


async def test_the_confirmation_is_keyed_on_the_users_question(
    rollback_session: AsyncSession,
) -> None:
    message_id = await _conversation(rollback_session)
    await record_feedback(message_id, 1, tester="aradhana", session=rollback_session)

    row = (
        await rollback_session.execute(
            text(
                "SELECT phrase_key, phrase_raw, resource_id FROM confirmations "
                "ORDER BY id DESC LIMIT 1"
            )
        )
    ).one()
    assert row.phrase_raw == QUESTION
    assert row.phrase_key == normalise_phrase(QUESTION)
    assert row.resource_id == MANDI


# --- a thumbs down does not ------------------------------------------------


async def test_a_thumbs_down_is_recorded_but_changes_no_ranking(
    rollback_session: AsyncSession,
) -> None:
    """A dislike may be about the prose rather than the dataset, and one click
    cannot tell them apart."""
    before = await _confirm_count(rollback_session)
    message_id = await _conversation(rollback_session)

    result = await record_feedback(
        message_id, -1, comment="wrong state", tester="aradhana", session=rollback_session
    )

    assert not result.confirmation_recorded
    assert await _confirm_count(rollback_session) == before

    stored = (
        await rollback_session.execute(
            text("SELECT rating, comment FROM feedback WHERE message_id = :m"),
            {"m": message_id},
        )
    ).one()
    assert stored.rating == -1
    assert stored.comment == "wrong state"


# --- changing your mind ----------------------------------------------------


async def test_rating_twice_updates_rather_than_duplicating(
    rollback_session: AsyncSession,
) -> None:
    """Clicking twice must not inflate the signal."""
    message_id = await _conversation(rollback_session)
    await record_feedback(message_id, 1, tester="aradhana", session=rollback_session)
    await record_feedback(message_id, -1, tester="aradhana", session=rollback_session)

    rows = (
        await rollback_session.execute(
            text("SELECT rating FROM feedback WHERE message_id = :m"), {"m": message_id}
        )
    ).all()
    assert len(rows) == 1
    assert rows[0].rating == -1


async def test_two_testers_rate_independently(rollback_session: AsyncSession) -> None:
    message_id = await _conversation(rollback_session)
    await record_feedback(message_id, 1, tester="aradhana", session=rollback_session)
    await record_feedback(message_id, 1, tester="friend", session=rollback_session)

    count = (
        await rollback_session.execute(
            text("SELECT count(*) FROM feedback WHERE message_id = :m"), {"m": message_id}
        )
    ).scalar_one()
    assert count == 2


# --- what cannot be rated --------------------------------------------------


async def test_feedback_on_an_unknown_message_is_rejected(
    rollback_session: AsyncSession,
) -> None:
    with pytest.raises(UnknownMessageError):
        await record_feedback(999_999_999, 1, session=rollback_session)


async def test_feedback_on_a_user_turn_is_rejected(rollback_session: AsyncSession) -> None:
    sid = (
        await rollback_session.execute(text("INSERT INTO sessions DEFAULT VALUES RETURNING id"))
    ).scalar_one()
    user_message = int(
        (
            await rollback_session.execute(
                text(
                    "INSERT INTO messages (session_id, role, content) "
                    "VALUES (:sid, 'user', 'hello') RETURNING id"
                ),
                {"sid": str(sid)},
            )
        ).scalar_one()
    )
    with pytest.raises(NotAnAnswerError):
        await record_feedback(user_message, 1, session=rollback_session)


async def test_a_thumbs_up_on_a_turn_with_no_dataset_records_nothing(
    rollback_session: AsyncSession,
) -> None:
    """An out-of-scope turn chose no dataset, so there is nothing to confirm."""
    message_id = await _conversation(rollback_session, resource_id=None)
    result = await record_feedback(message_id, 1, session=rollback_session)
    assert not result.confirmation_recorded


async def test_an_invalid_rating_is_rejected() -> None:
    with pytest.raises(ValueError):
        await record_feedback(1, 0)


async def test_sessions_can_be_attributed_to_a_tester(
    rollback_session: AsyncSession,
) -> None:
    """A nullable placeholder until the login design is settled."""
    sid = (
        await rollback_session.execute(
            text("INSERT INTO sessions (tester) VALUES ('aradhana') RETURNING id")
        )
    ).scalar_one()
    stored = (
        await rollback_session.execute(
            text("SELECT tester FROM sessions WHERE id = :s"), {"s": str(sid)}
        )
    ).scalar_one()
    assert stored == "aradhana"
    assert isinstance(uuid.UUID(str(sid)), uuid.UUID)


# --- the review instrument -------------------------------------------------


async def test_the_session_list_aggregates_ratings(rollback_session: AsyncSession) -> None:
    """Without this endpoint the only way to read collected sessions is SQL."""
    message_id = await _conversation(rollback_session)
    await record_feedback(message_id, 1, tester="aradhana", session=rollback_session)

    row = (
        await rollback_session.execute(
            text(
                "SELECT s.id, count(*) FILTER (WHERE m.role='assistant') AS turns, "
                "       count(*) FILTER (WHERE f.rating = 1) AS liked, "
                "       min(m.content) FILTER (WHERE m.role='user') AS first_question "
                "FROM sessions s "
                "LEFT JOIN messages m ON m.session_id = s.id "
                "LEFT JOIN feedback f ON f.message_id = m.id "
                "WHERE m.id = :mid OR m.session_id = "
                "      (SELECT session_id FROM messages WHERE id = :mid) "
                "GROUP BY s.id"
            ),
            {"mid": message_id},
        )
    ).one()
    assert row.turns == 1
    assert row.liked == 1
    assert row.first_question == QUESTION


async def test_messages_carry_their_rating_for_review(
    rollback_session: AsyncSession,
) -> None:
    """A review page needs the verdict beside the answer it was given on."""
    message_id = await _conversation(rollback_session)
    await record_feedback(message_id, -1, tester="aradhana", session=rollback_session)

    row = (
        await rollback_session.execute(
            text(
                "SELECT m.id, m.role, f.rating FROM messages m "
                "LEFT JOIN feedback f ON f.message_id = m.id WHERE m.id = :mid"
            ),
            {"mid": message_id},
        )
    ).one()
    assert row.role == "assistant"
    assert row.rating == -1
