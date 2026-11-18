"""Live tests for fetching rows and recording confirmations.

Skipped without a database, a synced catalog, or DATAGOV_API_KEY, so the suite
still runs in a bare checkout.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import InterfaceError, OperationalError

from app.config import get_settings
from app.db.session import session_scope
from app.ogd_client.fetch import fetch_rows
from app.ogd_client.validate import InvalidColumnError, load_schema
from app.search.confirm import normalise_phrase, record_confirmation

pytestmark = pytest.mark.integration

# Mandi daily prices: large, updated daily, has a `state` column.
MANDI = "9ef84268-d588-465a-a308-a864a43d0070"


@pytest.fixture
async def mandi_schema():  # type: ignore[no-untyped-def]
    try:
        async with session_scope() as session:
            return await load_schema(session, MANDI)
    except (OperationalError, InterfaceError, OSError) as exc:  # pragma: no cover
        pytest.skip(f"no database available: {type(exc).__name__}")
    except LookupError:  # pragma: no cover
        pytest.skip("catalog not synced")


@pytest.fixture
def api_key() -> str:
    key = get_settings().datagov_api_key
    if not key:
        pytest.skip("DATAGOV_API_KEY not set")
    return key


async def test_schema_comes_from_the_local_catalog(mandi_schema) -> None:  # type: ignore[no-untyped-def]
    """No network needed to know a dataset's columns - the sync stored them."""
    assert "state" in mandi_schema.column_types
    assert "modal_price" in mandi_schema.column_types


async def test_fetches_real_rows(mandi_schema, api_key: str) -> None:  # type: ignore[no-untyped-def]
    result = await fetch_rows(MANDI, max_rows=5, schema=mandi_schema)
    assert result.rows_fetched == 5
    assert result.total_available > 100
    assert result.truncated
    assert {"state", "commodity", "modal_price"} <= set(result.columns)


async def test_rows_are_keyed_by_column_id_not_display_name(mandi_schema, api_key: str) -> None:  # type: ignore[no-untyped-def]
    result = await fetch_rows(MANDI, max_rows=1, schema=mandi_schema)
    assert "modal_price" in result.rows[0]
    assert "Modal Price" not in result.rows[0]


async def test_a_valid_filter_narrows_the_total(mandi_schema, api_key: str) -> None:  # type: ignore[no-untyped-def]
    unfiltered = await fetch_rows(MANDI, max_rows=1, schema=mandi_schema)
    filtered = await fetch_rows(MANDI, filters={"state": "Punjab"}, max_rows=1, schema=mandi_schema)
    assert filtered.total_available < unfiltered.total_available
    assert filtered.rows[0]["state"] == "Punjab"


async def test_an_invalid_filter_never_reaches_the_api(mandi_schema, api_key: str) -> None:  # type: ignore[no-untyped-def]
    """data.gov.in answers an unknown column with 200 and zero rows, which is
    indistinguishable from a genuine empty result. This must fail first."""
    with pytest.raises(InvalidColumnError) as exc:
        await fetch_rows(MANDI, filters={"nosuchcol": "x"}, schema=mandi_schema)
    assert "available columns" in str(exc.value)


async def test_confirmation_writes_both_the_log_and_the_counter(mandi_schema) -> None:  # type: ignore[no-untyped-def]
    phrase = "integration test phrase for mandi prices"
    async with session_scope() as session:
        before = (
            await session.execute(
                text("SELECT confirm_count FROM datasets WHERE resource_id = :r"),
                {"r": MANDI},
            )
        ).scalar_one()

    key = await record_confirmation(phrase, MANDI, client="203.0.113.9")
    assert key == normalise_phrase(phrase)

    async with session_scope() as session:
        after = (
            await session.execute(
                text("SELECT confirm_count FROM datasets WHERE resource_id = :r"),
                {"r": MANDI},
            )
        ).scalar_one()
        logged = (
            await session.execute(
                text(
                    "SELECT phrase_raw, client_hash FROM confirmations "
                    "WHERE phrase_key = :k ORDER BY id DESC LIMIT 1"
                ),
                {"k": key},
            )
        ).one()

    assert after == before + 1
    assert logged.phrase_raw == phrase
    # The client identifier is hashed, never stored raw.
    assert logged.client_hash and "203.0.113.9" not in logged.client_hash


async def test_unknown_resource_is_rejected(mandi_schema) -> None:  # type: ignore[no-untyped-def]
    """The foreign key stops a counter being inflated for a dataset we do not
    have."""
    with pytest.raises(Exception):  # noqa: B017 - driver-specific IntegrityError
        await record_confirmation("whatever", "00000000-0000-0000-0000-000000000000")
