"""Shared test fixtures."""

import pytest

from app.cache.redis_cache import close as close_redis
from app.db.session import dispose_engine


@pytest.fixture(autouse=True)
async def _reset_pools_between_tests():  # type: ignore[no-untyped-def]
    """Dispose the Postgres engine AND the Redis client after every test.

    pytest-asyncio gives each test its own event loop, while both clients are
    cached process-wide. A pool created in test 1's loop is unusable in test
    2's, and the symptom is misleading in each case: Postgres raises
    "Event loop is closed" surfacing as an AttributeError, and Redis simply
    fails its ping, so a test that needs it SKIPS with "redis not reachable"
    while the server is perfectly healthy.

    The second one was found after the first: the same bug, a second pool,
    and a skip is quieter than a failure.
    """
    yield
    await dispose_engine()
    await close_redis()
