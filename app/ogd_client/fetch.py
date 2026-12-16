"""Fetch dataset rows from GET /resource/{resource_id}.

Verified against the live API (2026-11-18):
  * Envelope carries `records`, `total`, `count`, `limit`, `offset` plus the
    dataset's own metadata.
  * Rows are keyed by column id (`state`, `modal_price`), not display name.
  * `offset` paging works; limit=1000 is served.
  * `filters[<id>]=<value>` filters server-side and `total` reflects it.
  * An UNKNOWN filter column returns 200 with total 0 rather than an error,
    which is why every request is validated against the stored schema first.

No caching here. The PRD's Redis read-through cache (FR5) is deliberately
deferred: this module proves the fetch path first.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.cache.redis_cache import cache_get, cache_key, cache_set
from app.catalog.ogd_lists import build_http_client
from app.config import Settings, get_settings
from app.db.session import session_scope
from app.ogd_client.validate import DatasetSchema, load_schema, validate_request

logger = logging.getLogger(__name__)

# The PRD's numbers. 1000/page is served, so 500 is deliberately conservative -
# the catalog sync showed large responses failing mid-body at 1000.
PAGE_SIZE = 500
MAX_ROWS = 5_000

RETRYABLE = (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError)


class MissingApiKeyError(RuntimeError):
    """/resource requires a key, unlike /lists."""


class OgdFetchError(RuntimeError):
    """The endpoint returned something unusable."""


@dataclass(frozen=True)
class FetchResult:
    """Rows plus an honest account of what was and was not retrieved."""

    resource_id: str
    title: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    total_available: int = 0
    pages: int = 0
    truncated: bool = False
    # True when the rows came from Redis rather than data.gov.in.
    cache_hit: bool = False

    @property
    def rows_fetched(self) -> int:
        return len(self.rows)


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    logger.warning(
        "/resource request failed (attempt %s): %s: %s - retrying",
        state.attempt_number,
        type(exc).__name__,
        exc,
    )


@retry(
    retry=retry_if_exception_type(RETRYABLE),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    before_sleep=_log_retry,
    reraise=True,
)
async def _get_page(
    client: httpx.AsyncClient,
    settings: Settings,
    resource_id: str,
    offset: int,
    limit: int,
    filters: dict[str, str] | None,
    fields: list[str] | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "api-key": settings.datagov_api_key,
        "format": "json",
        "offset": offset,
        "limit": limit,
    }
    for column, value in (filters or {}).items():
        params[f"filters[{column}]"] = value
    if fields:
        params["fields"] = ",".join(fields)

    response = await client.get(
        f"https://api.data.gov.in/resource/{resource_id}",
        params=params,
        timeout=settings.ogd_timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise OgdFetchError(f"expected a JSON object, got {type(payload).__name__}")
    return payload


def _normalise(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Reduce the envelope to (records, total)."""
    records = payload.get("records")
    if records is None:
        records = []
    if not isinstance(records, list):
        raise OgdFetchError(f"`records` was {type(records).__name__}, expected a list")
    try:
        total = int(payload.get("total") or 0)
    except (TypeError, ValueError):
        total = 0
    return [r for r in records if isinstance(r, dict)], total


async def fetch_rows(
    resource_id: str,
    filters: dict[str, str] | None = None,
    fields: list[str] | None = None,
    max_rows: int = MAX_ROWS,
    schema: DatasetSchema | None = None,
    settings: Settings | None = None,
) -> FetchResult:
    """Download rows for one dataset, validating the request first.

    Validation is not optional politeness: an unknown filter column returns
    200 with zero rows, so without it a typo looks exactly like "no data".
    """
    settings = settings or get_settings()

    # VALIDATE BEFORE CHECKING THE KEY. Both are failures, but they are not
    # equally useful: an unknown filter column is a caller bug that costs
    # nothing to detect, while a missing key is an environment problem. When
    # both are true, reporting the key first hides the bug behind a setup
    # step, and fixing the key does not make the request correct.
    #
    # CI found this. The test asserting it needs no API key passed only
    # because a key happened to be configured locally.
    if schema is None:
        async with session_scope() as session:
            schema = await load_schema(session, resource_id)
    validate_request(schema, filters, fields)

    if not settings.datagov_api_key:
        raise MissingApiKeyError(
            "DATAGOV_API_KEY is not set. /lists needs no key but /resource does; "
            "put it in .env (never .env.example, which is committed)."
        )

    # Read-through cache, keyed on the LOGICAL query rather than each page,
    # so one key serves a whole fetch instead of ten.
    key = cache_key(
        resource_id,
        {"filters": filters or {}, "fields": fields or [], "max_rows": max_rows},
    )
    cached = await cache_get(key, settings)
    if cached is not None:
        logger.info("cache hit for %s", resource_id)
        return FetchResult(
            resource_id=resource_id,
            title=schema.title if schema else resource_id,
            columns=list(cached.get("columns") or []),
            rows=list(cached.get("rows") or []),
            total_available=int(cached.get("total_available") or 0),
            pages=int(cached.get("pages") or 0),
            truncated=bool(cached.get("truncated")),
            cache_hit=True,
        )

    rows: list[dict[str, Any]] = []
    total = 0
    pages = 0

    async with build_http_client(settings) as client:
        while len(rows) < max_rows:
            limit = min(PAGE_SIZE, max_rows - len(rows))
            payload = await _get_page(
                client, settings, resource_id, len(rows), limit, filters, fields
            )
            page_rows, total = _normalise(payload)
            pages += 1
            if not page_rows:
                break
            rows.extend(page_rows)
            logger.info("page %s: %s rows (%s/%s)", pages, len(page_rows), len(rows), total)
            if len(rows) >= total:
                break

    columns = fields or (schema.column_ids if schema else [])
    if rows:
        seen: dict[str, None] = {}
        for row in rows:
            # NOT `key`: that name holds the cache key computed above, and
            # shadowing it here silently wrote every cached response under
            # the last column name instead. The cache looked dead because
            # every read missed, and nothing errored.
            for column in row:
                seen.setdefault(column, None)
        columns = list(seen)

    result = FetchResult(
        resource_id=resource_id,
        title=schema.title if schema else resource_id,
        columns=columns,
        rows=rows,
        total_available=total,
        pages=pages,
        truncated=len(rows) < total,
    )
    # Only cache a complete, non-empty fetch. An empty result may be a
    # transient upstream problem, and caching it for 24 hours would make a
    # blip look permanent.
    if rows:
        await cache_set(
            key,
            {
                "columns": result.columns,
                "rows": result.rows,
                "total_available": result.total_available,
                "pages": result.pages,
                "truncated": result.truncated,
            },
            settings,
        )
    return result
