"""GET /v1/sessions/{id}/messages - conversation history."""

import uuid

from fastapi import APIRouter, Query
from sqlalchemy import text

from app.api.errors import UNKNOWN_SESSION, ApiError
from app.api.schemas import (
    MessageOut,
    SessionListResponse,
    SessionMessagesResponse,
    SessionSummary,
)
from app.db.session import session_scope

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])


@router.get("", response_model=SessionListResponse)
async def list_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    tester: str | None = Query(default=None),
) -> SessionListResponse:
    """Recent sessions, newest first.

    This is the review instrument: without it the only way to read collected
    test sessions is SQL.
    """
    where = "WHERE s.tester = :tester" if tester else ""
    async with session_scope() as session:
        rows = (
            await session.execute(
                text(
                    "SELECT s.id, s.tester, s.created_at, s.last_active_at, "
                    "  count(*) FILTER (WHERE m.role = 'assistant') AS turns, "
                    "  count(f.id) AS rated, "
                    "  count(*) FILTER (WHERE f.rating = 1) AS liked, "
                    "  count(*) FILTER (WHERE f.rating = -1) AS disliked, "
                    # NOT min(content): that is the alphabetically smallest
                    # question, which showed a follow-up as the session's
                    # opening line. Earliest means ordered by time.
                    "  (SELECT u.content FROM messages u "
                    "    WHERE u.session_id = s.id AND u.role = 'user' "
                    "    ORDER BY u.created_at, u.id LIMIT 1) AS first_question "
                    "FROM sessions s "
                    "LEFT JOIN messages m ON m.session_id = s.id "
                    "LEFT JOIN feedback f ON f.message_id = m.id "
                    f"{where} "
                    "GROUP BY s.id, s.tester, s.created_at, s.last_active_at "
                    "ORDER BY s.last_active_at DESC LIMIT :limit"
                ),
                {"limit": limit, "tester": tester},
            )
        ).all()

    return SessionListResponse(
        sessions=[
            SessionSummary(
                id=r.id,
                tester=r.tester,
                created_at=r.created_at.isoformat(),
                last_active_at=r.last_active_at.isoformat(),
                turns=int(r.turns or 0),
                rated=int(r.rated or 0),
                liked=int(r.liked or 0),
                disliked=int(r.disliked or 0),
                first_question=r.first_question,
            )
            for r in rows
        ]
    )


@router.get("/{session_id}/messages", response_model=SessionMessagesResponse)
async def messages(
    session_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=200),
) -> SessionMessagesResponse:
    async with session_scope() as session:
        exists = (
            await session.execute(
                text("SELECT 1 FROM sessions WHERE id = :id"), {"id": str(session_id)}
            )
        ).scalar_one_or_none()
        if not exists:
            # An unknown id is a 404, not an empty list. An empty list would
            # tell a client its conversation exists and has no messages.
            raise ApiError(404, UNKNOWN_SESSION, f"session {session_id} does not exist")

        rows = (
            await session.execute(
                text(
                    "SELECT m.id, m.role, m.content, m.resource_id, "
                    "       m.prompt_version, m.created_at, f.rating "
                    "FROM messages m "
                    "LEFT JOIN feedback f ON f.message_id = m.id "
                    "WHERE m.session_id = :sid "
                    "ORDER BY m.created_at, m.id LIMIT :limit"
                ),
                {"sid": str(session_id), "limit": limit},
            )
        ).all()

    return SessionMessagesResponse(
        session_id=session_id,
        messages=[
            MessageOut(
                id=r.id,
                role=r.role,
                content=r.content,
                resource_id=r.resource_id,
                prompt_version=r.prompt_version,
                rating=r.rating,
                created_at=r.created_at.isoformat() if r.created_at else None,
            )
            for r in rows
        ],
    )
