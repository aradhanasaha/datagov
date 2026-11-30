"""Redis, treated as an optimisation that is allowed to be absent.

The PRD is explicit: "If Redis is down, the app logs a warning and calls
data.gov.in directly; Redis is never required for correctness." Everything
here honours that - each operation catches its own failures and returns a
miss, so a dead cache degrades the service to its uncached speed rather than
breaking it.

Only rebuildable data lives here: fetched rows (reconstructable from
data.gov.in) and rate-limit counters (whose loss costs one extra minute of
allowance). Nothing is stored that cannot be regenerated, which is why the
container runs with persistence off.
"""

import hashlib
import json
import logging
from functools import lru_cache
from typing import Any

import redis.asyncio as redis

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# One warning per process per failure kind. A cache that is down should not
# produce a log line per request.
_warned: set[str] = set()


def _warn_once(kind: str, exc: BaseException) -> None:
    if kind not in _warned:
        _warned.add(kind)
        logger.warning(
            "redis unavailable (%s): %s: %s - continuing without the cache",
            kind,
            type(exc).__name__,
            exc,
        )


@lru_cache
def get_redis(url: str) -> redis.Redis:
    """A lazily-created client.

    `decode_responses=False` because values are JSON bytes, and short timeouts
    because a slow cache must never cost more than the call it was meant to
    save.
    """
    return redis.from_url(
        url,
        decode_responses=False,
        socket_timeout=1.0,
        socket_connect_timeout=1.0,
        retry_on_timeout=False,
    )


def cache_key(resource_id: str, params: dict[str, Any]) -> str:
    """The PRD's key: resource id plus a hash of the sorted params.

    Sorted so that the same logical query produces the same key regardless of
    dict ordering.
    """
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    return f"ogd:{resource_id}:{digest}"


async def cache_get(key: str, settings: Settings | None = None) -> Any | None:
    """Read a cached value, or None on a miss OR any failure."""
    settings = settings or get_settings()
    if not settings.cache_enabled:
        return None
    try:
        raw = await get_redis(settings.redis_url).get(key)
    except Exception as exc:
        _warn_once("get", exc)
        return None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        # A corrupt entry is a miss, not an error.
        logger.warning("discarding unreadable cache entry %s", key)
        return None


async def cache_set(key: str, value: Any, settings: Settings | None = None) -> bool:
    """Store a value. Returns whether it was actually stored."""
    settings = settings or get_settings()
    if not settings.cache_enabled:
        return False
    try:
        payload = json.dumps(value, separators=(",", ":"), default=str).encode("utf-8")
    except (TypeError, ValueError) as exc:
        logger.warning("value for %s is not JSON-serialisable: %s", key, exc)
        return False

    if len(payload) > settings.cache_max_bytes:
        # One huge response should not evict everything else under
        # allkeys-lru. Fetching it again is cheaper than losing the cache.
        logger.info(
            "not caching %s: %.1f MB exceeds the %.1f MB limit",
            key,
            len(payload) / 1e6,
            settings.cache_max_bytes / 1e6,
        )
        return False

    try:
        await get_redis(settings.redis_url).set(key, payload, ex=settings.cache_ttl_seconds)
        return True
    except Exception as exc:
        _warn_once("set", exc)
        return False


async def incr_window(
    key: str, window_seconds: int, settings: Settings | None = None
) -> int | None:
    """Increment a fixed-window counter, returning its new value.

    None means the cache could not answer - the caller decides whether to
    allow or deny, and for a rate limiter the honest default is to allow.
    """
    settings = settings or get_settings()
    try:
        client = get_redis(settings.redis_url)
        pipe = client.pipeline()
        pipe.incr(key)
        pipe.expire(key, window_seconds)
        count, _ = await pipe.execute()
        return int(count)
    except Exception as exc:
        _warn_once("incr", exc)
        return None


async def ping(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    try:
        return bool(await get_redis(settings.redis_url).ping())
    except Exception:
        return False


async def close() -> None:
    """Close pooled connections at shutdown."""
    settings = get_settings()
    try:
        await get_redis(settings.redis_url).aclose()
    except Exception:  # pragma: no cover - shutdown best effort
        pass
    get_redis.cache_clear()
