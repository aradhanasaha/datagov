"""Async engine and session factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings


@lru_cache
def get_engine() -> AsyncEngine:
    """The shared engine.

    IMPORTANT: an async engine's pool belongs to the event loop that first used
    it. A second asyncio.run() in the same process inherits connections from
    the closed loop and fails with "Event loop is closed", so anything running
    more than one loop (tests, a script that calls asyncio.run twice) must call
    dispose_engine() between them. A server process has one loop and is fine.
    """
    return create_async_engine(get_settings().database_url, pool_pre_ping=True)


async def dispose_engine() -> None:
    """Close pooled connections and drop the cached engine and factory.

    Call this when an event loop is about to end, so the next loop starts with
    a clean pool instead of connections bound to a dead one.
    """
    if get_engine.cache_info().currsize:
        await get_engine().dispose()
    get_engine.cache_clear()
    get_session_factory.cache_clear()


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False)


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Open a session, commit on success, roll back on failure."""
    async with get_session_factory()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
