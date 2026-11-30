"""GET /v1/sessions/{id}/messages - conversation history."""

import uuid

from fastapi import APIRouter, Query
from sqlalchemy import text

from app.api.errors import UNKNOWN_SESSION, ApiError
from app.api.schemas import MessageOut, SessionMessagesResponse
from app.db.session import session_scope

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])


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
                    "SELECT id, role, content, resource_id, prompt_version "
                    "FROM messages WHERE session_id = :sid "
                    "ORDER BY created_at, id LIMIT :limit"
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
            )
            for r in rows
        ],
    )
