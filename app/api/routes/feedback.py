"""POST /v1/feedback - a thumbs up or down on an answer.

A thumbs up is the only user action in the chat flow that teaches the search
ranking anything, so this endpoint is where the learning loop closes.
"""

import logging

from fastapi import APIRouter

from app.api.errors import BAD_REQUEST, ApiError
from app.api.schemas import FeedbackRequest, FeedbackResponse
from app.feedback.service import NotAnAnswerError, UnknownMessageError, record_feedback

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    try:
        result = await record_feedback(
            message_id=payload.message_id,
            rating=payload.rating,
            comment=payload.comment,
            tester=payload.tester,
        )
    except UnknownMessageError as exc:
        raise ApiError(404, "unknown_message", str(exc)) from exc
    except NotAnAnswerError as exc:
        raise ApiError(400, BAD_REQUEST, str(exc)) from exc

    return FeedbackResponse(
        message_id=result.message_id,
        rating=result.rating,
        resource_id=result.resource_id,
        confirmation_recorded=result.confirmation_recorded,
        confirm_count=result.confirm_count,
    )
