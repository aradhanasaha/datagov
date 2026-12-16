"""One error shape for the whole API.

    {"error": {"code", "message", "request_id"}}

The request id is included so a user reporting a failure can quote something
that finds the exact log lines for their turn.
"""

from fastapi import HTTPException

from app.observability.logging import current_request_id


class ApiError(HTTPException):
    """An HTTPException carrying the PRD's error codes."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.code = code
        self.message = message


def error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message, "request_id": current_request_id()}}


# The PRD's codes. Named rather than inlined so a route cannot invent a new one.
BAD_REQUEST = "invalid_input"
UNKNOWN_SESSION = "unknown_session"
UNKNOWN_DATASET = "unknown_dataset"
RATE_LIMITED = "rate_limited"
UPSTREAM_DATA = "datagov_error"
UPSTREAM_LLM = "llm_unavailable"
UPSTREAM_TIMEOUT = "upstream_timeout"
INTERNAL = "internal_error"
