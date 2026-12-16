"""The FastAPI application.

    uvicorn app.main:app --reload

Every request gets an id, carried in a ContextVar so modules that know nothing
about HTTP still log it, and returned in both the `X-Request-ID` header and
any error body.
"""

import logging
import pathlib
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.errors import BAD_REQUEST, INTERNAL, ApiError, error_body
from app.api.routes import chat, datasets, feedback, health, sandbox, sessions
from app.cache.redis_cache import close as close_redis
from app.config import get_settings
from app.db.session import dispose_engine
from app.observability.logging import configure_logging, new_request_id, request_id_var

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    logger.info(
        "starting: model=%s planner_effort=%s rate_limit=%s/min",
        settings.openai_chat_model,
        settings.planner_reasoning_effort,
        settings.rate_limit_per_minute,
    )
    yield
    # The engine's pool belongs to this loop; dispose it so shutdown is clean.
    await dispose_engine()
    await close_redis()


app = FastAPI(
    title="data.gov.in conversational search",
    version="0.1.0",
    lifespan=lifespan,
)

_settings = get_settings()
if _settings.cors_allow_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_settings.cors_allow_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[object]]
) -> object:
    """Attach a request id and log the outcome of every request."""
    request_id = request.headers.get("x-request-id") or new_request_id()
    token = request_id_var.set(request_id)
    started = time.monotonic()
    try:
        response = await call_next(request)
        elapsed = int((time.monotonic() - started) * 1000)
        logger.info(
            "%s %s -> %s in %sms",
            request.method,
            request.url.path,
            getattr(response, "status_code", "?"),
            elapsed,
        )
        response.headers["X-Request-ID"] = request_id  # type: ignore[attr-defined]
        return response
    finally:
        request_id_var.reset(token)


@app.exception_handler(ApiError)
async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    logger.warning("%s %s -> %s %s", request.method, request.url.path, exc.status_code, exc.code)
    return JSONResponse(status_code=exc.status_code, content=error_body(exc.code, exc.message))


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Starlette's own 404s and 405s, rewritten into the single error shape.

    Without this an unmatched route returns {"detail": "Not Found"} and the
    claim that every error looks the same is false.
    """
    if isinstance(exc, ApiError):
        return await handle_api_error(request, exc)
    codes = {404: "not_found", 405: "method_not_allowed"}
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(codes.get(exc.status_code, INTERNAL), str(exc.detail)),
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Pydantic's shape, rewritten into the PRD's single error shape."""
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    message = first.get("msg", "invalid request")
    return JSONResponse(
        status_code=400,
        content=error_body(BAD_REQUEST, f"{field}: {message}" if field else message),
    )


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Never leak a stack trace to a caller; always leave one in the log."""
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=error_body(INTERNAL, "An unexpected error occurred."),
    )


app.include_router(health.router)
app.include_router(chat.router)
app.include_router(sessions.router)
app.include_router(datasets.router)
app.include_router(feedback.router)
app.include_router(sandbox.router)

WEB_DIR = pathlib.Path(__file__).parent / "web"

# Shared stylesheet and ES modules. A mount rather than a route per file; the
# HTML pages keep their own routes so each can say what it is for.
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """The app: the chat window and the sandbox, in one document (FR13).

    No CDN and no build step - plain ES modules. The charts are hand-rolled
    SVG so the mark specs are exact and the page keeps working with the PRD's
    same-origin CORS policy.

    ONE DOCUMENT, TWO VIEWS. The rail shows and hides views; it does not
    navigate. That is not a stylistic choice: a page load destroys the chat
    log and the sandbox's loaded schema, so two documents would mean
    serializing both and rebuilding them on every switch, and stored state
    can drift from what the server actually said. Nothing is destroyed here,
    so nothing has to be restored.
    """
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/sandbox", include_in_schema=False)
async def sandbox_page() -> FileResponse:
    """Drive the deterministic engine by hand.

    The chat path with the two LLM calls taken off: search the catalog, pick a
    dataset, choose a calculation, see what it was computed from. It is the
    honest view of the retrieval and compute layers, and the tool for deciding
    whether a wrong answer came from the planner choosing badly or from the
    computation - which previously meant writing a throwaway script.

    The SAME document as `/`, which opens on the sandbox view because of the
    path. The URL is kept so the view is still linkable and the back button
    still has somewhere to go.
    """
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/sessions", include_in_schema=False)
async def sessions_page() -> FileResponse:
    """Review collected test sessions.

    The instrument the test-session plan depends on: without it, the only way
    to read what testers asked and how they rated it is SQL.
    """
    return FileResponse(WEB_DIR / "sessions.html", media_type="text/html")
