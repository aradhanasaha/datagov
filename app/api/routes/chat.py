"""POST /v1/chat - ask a question, or follow up on the last one.

The route is deliberately thin. It validates input, applies the rate limit,
calls the orchestrator and maps the result onto the PRD's response shape. All
the judgement lives in the modules below it.
"""

import logging

from fastapi import APIRouter, Request

from app.api.errors import RATE_LIMITED, UNKNOWN_SESSION, ApiError
from app.api.ratelimit import RedisRateLimiter
from app.api.schemas import ChatRequest, ChatResponse, to_chat_response
from app.config import get_settings
from app.feedback.service import set_session_tester
from app.orchestrator.history import UnknownSessionError
from app.orchestrator.service import answer_question

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["chat"])

# One limiter for the process. See app/api/ratelimit.py for what that costs.
_limiter: RedisRateLimiter | None = None


def get_limiter() -> RedisRateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = RedisRateLimiter(get_settings().rate_limit_per_minute)
    return _limiter


def client_key(request: Request) -> str:
    """Identify the caller for rate limiting.

    X-Forwarded-For is trusted because v1 sits behind Caddy or nginx on a
    single instance. Exposed directly to the internet it would be spoofable,
    so this assumption belongs with the deployment, not with the code.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    allowed, retry_after = await get_limiter().check_async(client_key(request))
    if not allowed:
        raise ApiError(
            429,
            RATE_LIMITED,
            f"Too many requests. Try again in {retry_after} seconds.",
        )

    try:
        turn = await answer_question(payload.message.strip(), session_id=payload.session_id)
    except UnknownSessionError as exc:
        raise ApiError(404, UNKNOWN_SESSION, str(exc)) from exc

    # Attribute the session once a turn has created or confirmed it.
    if payload.tester:
        await set_session_tester(turn.session_id, payload.tester.strip())

    logger.info(
        "turn complete: type=%s verified=%s rows=%s latency=%sms tokens=%s",
        turn.type,
        turn.answer_verified,
        turn.rows_fetched,
        turn.latency_ms,
        turn.usage,
    )
    # A failed turn is still a 200: the orchestrator has recorded it, and the
    # body says type="error" with the reason. The request itself was fine.
    return to_chat_response(turn)
