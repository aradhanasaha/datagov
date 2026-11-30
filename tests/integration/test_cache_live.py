"""Redis against a real server, including what happens when it is gone.

The PRD's rule is the thing under test: "If Redis is down, the app logs a
warning and calls data.gov.in directly; Redis is never required for
correctness."
"""

import pytest

from app.api.ratelimit import RedisRateLimiter
from app.cache import redis_cache
from app.cache.redis_cache import cache_get, cache_key, cache_set, ping
from app.config import Settings, get_settings

pytestmark = pytest.mark.integration


@pytest.fixture
async def redis_up() -> None:
    if not await ping():
        pytest.skip("redis not reachable")


def _settings(**overrides: object) -> Settings:
    base = get_settings().model_dump()
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


# --- the key ---------------------------------------------------------------


def test_the_key_follows_the_prd_shape() -> None:
    key = cache_key("abc-123", {"filters": {"state": "Punjab"}})
    assert key.startswith("ogd:abc-123:")


def test_param_order_does_not_change_the_key() -> None:
    """Sorted params, so the same logical query is one cache entry."""
    a = cache_key("r", {"filters": {"a": "1", "b": "2"}, "fields": []})
    b = cache_key("r", {"fields": [], "filters": {"b": "2", "a": "1"}})
    assert a == b


def test_different_filters_are_different_keys() -> None:
    assert cache_key("r", {"filters": {"state": "Punjab"}}) != cache_key(
        "r", {"filters": {"state": "Kerala"}}
    )


# --- round trip ------------------------------------------------------------


async def test_a_value_survives_a_round_trip(redis_up: None) -> None:
    key = cache_key("test-roundtrip", {"n": 1})
    assert await cache_set(key, {"rows": [{"a": 1}], "total_available": 1})
    assert (await cache_get(key))["rows"] == [{"a": 1}]


async def test_a_miss_returns_none(redis_up: None) -> None:
    assert await cache_get(cache_key("test-never-written", {"n": 999})) is None


async def test_an_oversized_payload_is_not_cached(redis_up: None) -> None:
    """One huge response must not evict everything else under allkeys-lru."""
    key = cache_key("test-huge", {"n": 2})
    big = {"rows": [{"pad": "x" * 500} for _ in range(400)]}
    assert not await cache_set(key, big, _settings(cache_max_bytes=1_000))
    assert await cache_get(key) is None


async def test_caching_can_be_switched_off(redis_up: None) -> None:
    off = _settings(cache_enabled=False)
    key = cache_key("test-disabled", {"n": 3})
    assert not await cache_set(key, {"rows": []}, off)
    assert await cache_get(key, off) is None


# --- degradation: the PRD's actual requirement -----------------------------


async def test_a_dead_cache_reads_as_a_miss_not_an_error() -> None:
    """Pointed at a closed port, every read must return None quietly."""
    dead = _settings(redis_url="redis://127.0.0.1:1/0")
    redis_cache._warned.clear()
    assert await cache_get(cache_key("r", {"n": 1}), dead) is None


async def test_a_dead_cache_fails_writes_quietly() -> None:
    dead = _settings(redis_url="redis://127.0.0.1:1/0")
    redis_cache._warned.clear()
    assert await cache_set(cache_key("r", {"n": 1}), {"rows": []}, dead) is False


async def test_a_dead_cache_is_warned_about_once_not_per_request() -> None:
    """A cache that is down should not produce a log line per request."""
    dead = _settings(redis_url="redis://127.0.0.1:1/0")
    redis_cache._warned.clear()
    for _ in range(3):
        await cache_get(cache_key("r", {"n": 1}), dead)
    assert redis_cache._warned == {"get"}


async def test_ping_reports_a_dead_cache_as_down() -> None:
    assert not await ping(_settings(redis_url="redis://127.0.0.1:1/0"))


# --- rate limiting ---------------------------------------------------------


async def test_the_redis_limiter_counts_across_calls(redis_up: None) -> None:
    import uuid

    limiter = RedisRateLimiter(per_minute=3)
    client = f"test-{uuid.uuid4().hex[:8]}"
    results = [await limiter.check_async(client) for _ in range(4)]
    assert [allowed for allowed, _ in results] == [True, True, True, False]
    assert results[-1][1] > 0


async def test_the_limiter_falls_back_when_redis_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Degraded, not removed: a dead cache must not mean an unlimited API."""

    async def no_redis(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr("app.cache.redis_cache.incr_window", no_redis)
    limiter = RedisRateLimiter(per_minute=2)
    assert (await limiter.check_async("ip"))[0] is True
    assert (await limiter.check_async("ip"))[0] is True
    assert (await limiter.check_async("ip"))[0] is False


# --- the read-through cache in situ ----------------------------------------


@pytest.fixture
def api_key() -> str:
    key = get_settings().datagov_api_key
    if not key:
        pytest.skip("DATAGOV_API_KEY not set")
    return key


async def test_a_second_fetch_is_served_from_the_cache(redis_up: None, api_key: str) -> None:
    from app.db.session import session_scope
    from app.ogd_client.fetch import fetch_rows
    from app.ogd_client.validate import load_schema

    mandi = "9ef84268-d588-465a-a308-a864a43d0070"
    async with session_scope() as session:
        schema = await load_schema(session, mandi)

    filters = {"state": "Maharashtra"}
    # Start cold. A previous run leaves this key behind, and "the first fetch
    # was a miss" is the whole assertion.
    from app.cache.redis_cache import get_redis

    await get_redis(get_settings().redis_url).delete(
        cache_key(mandi, {"filters": filters, "fields": [], "max_rows": 600})
    )

    first = await fetch_rows(mandi, filters=filters, max_rows=600, schema=schema)
    second = await fetch_rows(mandi, filters=filters, max_rows=600, schema=schema)

    assert not first.cache_hit
    assert second.cache_hit
    assert second.rows_fetched == first.rows_fetched
    assert second.columns == first.columns
    assert second.total_available == first.total_available


async def test_the_cache_writes_under_the_ogd_key_not_a_column_name(
    redis_up: None, api_key: str
) -> None:
    """Regression. `for key in row` shadowed the cache key, so every response
    was stored under the LAST COLUMN NAME ("modal_price"). Every read missed,
    nothing errored, and the cache looked merely useless rather than broken.
    """
    from app.cache.redis_cache import get_redis
    from app.db.session import session_scope
    from app.ogd_client.fetch import fetch_rows
    from app.ogd_client.validate import load_schema

    mandi = "9ef84268-d588-465a-a308-a864a43d0070"
    async with session_scope() as session:
        schema = await load_schema(session, mandi)
    await fetch_rows(mandi, filters={"state": "Kerala"}, max_rows=600, schema=schema)

    client = get_redis(get_settings().redis_url)
    for column in ("modal_price", "state", "district", "arrival_date"):
        assert await client.get(column) is None, f"cache wrote under {column!r}"
    assert await client.keys(f"ogd:{mandi}:*")
