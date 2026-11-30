"""Session and message persistence.

The only state a conversation keeps. Nothing here calls a model or the network.
"""

import json
import logging
import uuid
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.orchestrator.types import PreviousTurn, TurnResult

logger = logging.getLogger(__name__)

# The PRD's window. Enough to resolve "that" and "it"; short enough that a long
# conversation does not quietly grow the prompt.
HISTORY_TURNS = 6


class UnknownSessionError(LookupError):
    """The session id does not exist."""


async def create_session(session: AsyncSession) -> uuid.UUID:
    row = (await session.execute(text("INSERT INTO sessions DEFAULT VALUES RETURNING id"))).one()
    return uuid.UUID(str(row.id))


async def ensure_session(session: AsyncSession, session_id: uuid.UUID | None) -> uuid.UUID:
    """Return the given session, or start a new one.

    An unknown id is an error rather than a silent new session: a client that
    thinks it is continuing a conversation should be told it is not.
    """
    if session_id is None:
        return await create_session(session)
    exists = (
        await session.execute(
            text("SELECT 1 FROM sessions WHERE id = :id"), {"id": str(session_id)}
        )
    ).scalar_one_or_none()
    if not exists:
        raise UnknownSessionError(f"session {session_id} does not exist")
    await session.execute(
        text("UPDATE sessions SET last_active_at = now() WHERE id = :id"),
        {"id": str(session_id)},
    )
    return session_id


async def recent_messages(
    session: AsyncSession, session_id: uuid.UUID, limit: int = HISTORY_TURNS
) -> list[dict[str, Any]]:
    """The last few messages, oldest first."""
    rows = (
        await session.execute(
            text(
                "SELECT id, role, content, plan::text AS plan_json, resource_id, created_at "
                "FROM messages WHERE session_id = :sid "
                "ORDER BY created_at DESC, id DESC LIMIT :limit"
            ),
            {"sid": str(session_id), "limit": limit},
        )
    ).all()
    out: list[dict[str, Any]] = []
    for row in reversed(rows):
        plan = row.plan_json
        if isinstance(plan, str):
            try:
                plan = json.loads(plan)
            except json.JSONDecodeError:
                plan = None
        out.append(
            {
                "id": row.id,
                "role": row.role,
                "content": row.content,
                "plan": plan,
                "resource_id": row.resource_id,
            }
        )
    return out


def previous_turn(messages: list[dict[str, Any]]) -> PreviousTurn | None:
    """The most recent turn that actually resolved to a dataset.

    Skips clarifications and out-of-scope turns: they chose no dataset, so
    there is nothing to carry forward from them.
    """
    for message in reversed(messages):
        plan = message.get("plan") or {}
        resource_id = message.get("resource_id") or plan.get("resource_id")
        if not resource_id:
            continue
        return PreviousTurn(
            resource_id=str(resource_id),
            title=str(plan.get("dataset_title") or ""),
            question=str(plan.get("standalone_question") or message.get("content") or ""),
            filters=dict(plan.get("filters") or {}),
            aggregation=plan.get("aggregation"),
        )
    return None


async def save_turn(
    session: AsyncSession,
    session_id: uuid.UUID,
    question: str,
    result: TurnResult,
    dataset_title: str = "",
) -> int:
    """Record the user's question and the assistant's turn. Returns message id."""
    await session.execute(
        text("INSERT INTO messages (session_id, role, content) " "VALUES (:sid, 'user', :content)"),
        {"sid": str(session_id), "content": question},
    )

    plan_json: str | None = None
    resource_id: str | None = None
    prompt_version: str | None = None
    if result.plan is not None:
        plan = result.plan
        resource_id = plan.resource_id
        prompt_version = plan.prompt_version
        plan_json = json.dumps(
            {
                "action": plan.action,
                "standalone_question": plan.standalone_question,
                "resource_id": plan.resource_id,
                "dataset_title": dataset_title,
                "filters": plan.filters,
                "aggregation": (
                    {
                        "op": plan.aggregation.op,
                        "column": plan.aggregation.column,
                        "group_by": plan.aggregation.group_by,
                    }
                    if plan.aggregation
                    else None
                ),
                "confidence": plan.confidence,
            }
        )

    content = result.answer or (
        result.clarification.question if result.clarification else (result.error or "")
    )
    row = (
        await session.execute(
            text(
                "INSERT INTO messages "
                "(session_id, role, content, plan, resource_id, prompt_version) "
                "VALUES (:sid, 'assistant', :content, CAST(:plan AS jsonb), :rid, :pv) "
                "RETURNING id"
            ),
            {
                "sid": str(session_id),
                "content": content,
                "plan": plan_json,
                "rid": resource_id,
                "pv": prompt_version,
            },
        )
    ).one()
    return int(row.id)


async def log_turn(
    session: AsyncSession, session_id: uuid.UUID, message_id: int | None, result: TurnResult
) -> None:
    """Record metrics for the turn, successful or not.

    Failed turns are logged too: a log that only records successes cannot tell
    you a failure rate.
    """
    await session.execute(
        text(
            "INSERT INTO query_logs (message_id, session_id, latency_ms, prompt_tokens, "
            "completion_tokens, reasoning_tokens, rows_fetched, cache_hit, error) "
            "VALUES (:mid, :sid, :latency, :pt, :ct, :rt, :rows, :cache, :error)"
        ),
        {
            "mid": message_id,
            "sid": str(session_id),
            "latency": result.latency_ms,
            "pt": result.usage.input_tokens,
            "ct": result.usage.output_tokens,
            "rt": result.usage.reasoning_tokens,
            "rows": result.rows_fetched,
            "cache": result.cache_hit,
            "error": result.error,
        },
    )
