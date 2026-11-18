"""Client for data.gov.in's catalog listing endpoint, GET /lists.

Verified behaviour (2026-11-16):
  * Returns {"message","version","status","total","count","limit","offset","records"}
  * Works without an api-key at modest page sizes.
  * filters[active]=1 and notfilters[source]=visualize.data.gov.in strip
    inactive rows and visualiser artefacts.
  * Each record carries its full field schema: field[].{id,name,type}
  * There is NO free-text search: a `q=` parameter is silently ignored.
    filters[title]=<terms> does token-OR matching (case-insensitive, no
    stemming), which is a recall generator rather than a search.
"""

import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_BASE_PARAMS: dict[str, Any] = {
    "format": "json",
    "filters[active]": 1,
    "notfilters[source]": "visualize.data.gov.in",
    "sort[updated]": "desc",
}

RETRYABLE = (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError)


def _log_retry(state: RetryCallState) -> None:
    """Make retries audible.

    Without this a failed page is refetched silently and the only trace is a
    duplicated httpx log line, which is far too easy to miss.
    """
    exc = state.outcome.exception() if state.outcome else None
    logger.warning(
        "/lists request failed (attempt %s): %s: %s - retrying",
        state.attempt_number,
        type(exc).__name__,
        exc,
    )


# data.gov.in stalls requests that carry httpx's default User-Agent
# ("python-httpx/x.y.z"): verified 2026-11-18, the connection simply hangs
# until it times out, while any other UA answers in under a second. A generic
# client name is enough to get served; nothing identifying goes in here.
DEFAULT_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "datagov-chat/0.1",
}


def build_http_client(settings: Settings | None = None) -> httpx.AsyncClient:
    """Create an httpx client configured for data.gov.in.

    Always use this rather than httpx.AsyncClient() directly, so the
    User-Agent workaround above cannot be forgotten at a call site.
    """
    settings = settings or get_settings()
    return httpx.AsyncClient(
        headers=DEFAULT_HEADERS,
        timeout=settings.ogd_timeout_seconds,
    )


class OgdListsError(RuntimeError):
    """The listing endpoint returned something we cannot use."""


class OgdListsClient:
    """Pages the catalog listing endpoint.

    The caller owns the httpx client so a single connection pool is reused
    across the whole sync.
    """

    def __init__(self, client: httpx.AsyncClient, settings: Settings | None = None) -> None:
        self._client = client
        self._settings = settings or get_settings()

    def _params(self, offset: int, limit: int) -> dict[str, Any]:
        params = dict(_BASE_PARAMS)
        params["offset"] = offset
        params["limit"] = limit
        if self._settings.datagov_api_key:
            params["api-key"] = self._settings.datagov_api_key
        return params

    @retry(
        retry=retry_if_exception_type(RETRYABLE),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        before_sleep=_log_retry,
        reraise=True,
    )
    async def _get(self, offset: int, limit: int) -> dict[str, Any]:
        response = await self._client.get(
            self._settings.ogd_lists_base_url,
            params=self._params(offset, limit),
            timeout=self._settings.ogd_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise OgdListsError(f"expected a JSON object, got {type(payload).__name__}")
        return payload

    @staticmethod
    def _normalise(payload: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        """Reduce the response envelope to (total, records)."""
        try:
            total = int(payload.get("total") or 0)
        except (TypeError, ValueError):
            total = 0
        records = payload.get("records")
        if records is None:
            records = []
        if not isinstance(records, list):
            raise OgdListsError(f"`records` was {type(records).__name__}, expected a list")
        return total, [r for r in records if isinstance(r, dict)]

    async def total_available(self) -> int:
        """Number of active resources, via a limit=0 probe."""
        total, _ = self._normalise(await self._get(offset=0, limit=0))
        return total

    async def iter_pages(
        self, max_records: int | None = None
    ) -> AsyncIterator[tuple[int, list[dict[str, Any]]]]:
        """Yield (total, records) per page until the catalog is exhausted.

        Stops when a page comes back empty, which the endpoint does at the end
        of the catalog, so a wrong `total` cannot cause an endless loop.
        """
        page_size = self._settings.ogd_lists_page_size
        offset = 0
        total = 0

        while True:
            if max_records is not None:
                remaining = max_records - offset
                if remaining <= 0:
                    return
                limit = min(page_size, remaining)
            else:
                limit = page_size

            total, records = self._normalise(await self._get(offset=offset, limit=limit))
            if not records:
                logger.info("empty page at offset=%s; catalog exhausted", offset)
                return

            yield total, records
            offset += len(records)

            if total and offset >= total:
                return
