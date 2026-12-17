"""Integration tests run against a separate, seeded database.

Why: these tests WRITE (confirmations, counters). Pointed at the real catalog
they permanently pollute the ranking data - a test phrase ends up in the
confirmations log and inflates a real confirm_count.

What this does, once per session:
  1. creates `datagov_test` if it does not exist
  2. applies the real Alembic migration to it (in a subprocess, because
     alembic's env.py runs its own asyncio loop)
  3. seeds it from tests/fixtures/catalog.json - 140 REAL records covering the
     topics the tests use - and rebuilds term_df and corpus_stats

and for every test, repoints the application's settings at that database.

The fixture is committed, so a fresh checkout can run these without first
spending twenty minutes syncing 162k rows.
"""

import json
import os
import pathlib
import subprocess
import sys
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import asyncpg
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog.sync import _rebuild_corpus_stats, _rebuild_term_df, _upsert_page
from app.config import get_settings
from app.db.session import dispose_engine, get_engine, get_session_factory, session_scope

FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "catalog.json"
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent

_PREPARED = False


def _asyncpg_dsn(url: str, database: str | None = None) -> str:
    """Turn a SQLAlchemy URL into one asyncpg.connect understands."""
    plain = url.replace("postgresql+asyncpg://", "postgresql://")
    if database is None:
        return plain
    parts = urlsplit(plain)
    return f"{parts.scheme}://{parts.netloc}/{database}"


async def _ensure_database(test_url: str) -> None:
    """CREATE DATABASE if missing. Postgres has no IF NOT EXISTS for this."""
    name = urlsplit(test_url).path.lstrip("/")
    admin = await asyncpg.connect(_asyncpg_dsn(test_url, "postgres"))
    try:
        exists = await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", name)
        if not exists:
            await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()


def _migrate(test_url: str) -> None:
    """Apply the real migration, in a subprocess.

    Not imported and called directly: alembic's env.py calls asyncio.run(),
    which cannot nest inside the loop a test is already running on.
    """
    env = {**os.environ, "DATABASE_URL": test_url}
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"alembic upgrade failed:\n{result.stdout}\n{result.stderr}")


async def _seed(session: AsyncSession) -> int:
    """Load the committed fixture through the real sync code path."""
    records = json.loads(FIXTURE.read_text(encoding="utf-8"))
    written, _skipped = await _upsert_page(session, records)
    return written


@pytest.fixture(autouse=True)
async def test_database(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Point the app at the test database for the duration of each test."""
    global _PREPARED

    test_url = get_settings().test_database_url
    monkeypatch.setenv("DATABASE_URL", test_url)
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    if not _PREPARED:
        try:
            await _ensure_database(test_url)
        except (OSError, asyncpg.PostgresError) as exc:  # pragma: no cover
            # Locally a skip is right: someone running the unit tests without
            # Docker up should not see 85 failures. In CI it is the worst
            # possible outcome - every integration test skips, pytest exits 0,
            # and the run reports green having tested nothing. That is the same
            # shape as the eval that reported 85% retrieval while nobody could
            # get an answer, so CI sets REQUIRE_DB=1 and gets a hard failure.
            message = f"no database available: {type(exc).__name__}: {exc}"
            if os.environ.get("REQUIRE_DB") == "1":
                pytest.fail(message, pytrace=False)
            pytest.skip(message)
        _migrate(test_url)
        async with session_scope() as session:
            await _seed(session)
        async with session_scope() as session:
            await _rebuild_term_df(session)
            await _rebuild_corpus_stats(session)
        _PREPARED = True

    yield

    await dispose_engine()
    get_settings.cache_clear()


@pytest.fixture
async def rollback_session() -> AsyncIterator[AsyncSession]:
    """A session whose work is always rolled back.

    Write tests pass this to record_confirmation() so even the test database
    stays clean between runs.
    """
    async with get_session_factory()() as session:
        try:
            yield session
        finally:
            await session.rollback()
