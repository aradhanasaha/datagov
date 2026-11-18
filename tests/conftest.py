"""Shared test fixtures."""

import pytest

from app.db.session import dispose_engine


@pytest.fixture(autouse=True)
async def _reset_engine_between_tests():  # type: ignore[no-untyped-def]
    """Dispose the engine after every test.

    pytest-asyncio gives each test its own event loop, while the engine is
    cached process-wide. Without this, test 2 inherits connections created in
    test 1's closed loop and dies with "Event loop is closed", surfacing as a
    confusing AttributeError.
    """
    yield
    await dispose_engine()
