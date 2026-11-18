"""Fetch and confirmation tests against the seeded test database.

Schemas come from the seeded fixture. Row fetches are real calls to
data.gov.in and need DATAGOV_API_KEY; they skip without one.

Every write goes through `rollback_session`, so even the test database is
unchanged after a run.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import session_scope
from app.ogd_client.fetch import fetch_rows
from app.ogd_client.validate import InvalidColumnError, UnknownDatasetError, load_schema
from app.search.confirm import normalise_phrase, record_confirmation

pytestmark = pytest.mark.integration

# Mandi daily prices: in the fixture, large upstream, has a `state` column.
MANDI = "9ef84268-d588-465a-a308-a864a43d0070"


@pytest.fixture
async def mandi_schema():  # type: ignore[no-untyped-def]
    async with session_scope() as session:
        return await load_schema(session, MANDI)


@pytest.fixture
def api_key() -> str:
    key = get_settings().datagov_api_key
    if not key:
        pytest.skip("DATAGOV_API_KEY not set")
    return key


# --- schema, from the local catalog only -----------------------------------


async def test_schema_comes_from_the_catalog_without_a_network_call(mandi_schema) -> None:  # type: ignore[no-untyped-def]
    assert "state" in mandi_schema.column_types
    assert "modal_price" in mandi_schema.column_types
    assert mandi_schema.column_types["modal_price"] == "double"


async def test_unknown_resource_is_reported_clearly() -> None:
    with pytest.raises(UnknownDatasetError):
        async with session_scope() as session:
            await load_schema(session, "00000000-0000-0000-0000-000000000000")


# --- real fetches ----------------------------------------------------------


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


async def test_an_invalid_filter_never_reaches_the_api(mandi_schema) -> None:  # type: ignore[no-untyped-def]
    """data.gov.in answers an unknown column with 200 and zero rows, which is
    indistinguishable from a genuine empty result. This must fail first - and
    it needs no API key, because no call is made."""
    with pytest.raises(InvalidColumnError) as exc:
        await fetch_rows(MANDI, filters={"nosuchcol": "x"}, schema=mandi_schema)
    assert "available columns" in str(exc.value)
    assert "state" in str(exc.value)


# --- confirmations, all rolled back ----------------------------------------


async def test_confirmation_writes_both_the_log_and_the_counter(
    rollback_session: AsyncSession,
) -> None:
    phrase = "daily mandi prices"
    before = (
        await rollback_session.execute(
            text("SELECT confirm_count FROM datasets WHERE resource_id = :r"), {"r": MANDI}
        )
    ).scalar_one()

    key = await record_confirmation(phrase, MANDI, client="203.0.113.9", session=rollback_session)
    assert key == normalise_phrase(phrase)

    after = (
        await rollback_session.execute(
            text("SELECT confirm_count FROM datasets WHERE resource_id = :r"), {"r": MANDI}
        )
    ).scalar_one()
    logged = (
        await rollback_session.execute(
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


async def test_confirmations_are_rolled_back_between_tests() -> None:
    """Proves the isolation the previous test depends on: no residue."""
    async with session_scope() as session:
        rows = (
            await session.execute(
                text("SELECT count(*) FROM confirmations WHERE phrase_key = :k"),
                {"k": normalise_phrase("daily mandi prices")},
            )
        ).scalar_one()
    assert rows == 0


async def test_confirming_an_unknown_dataset_is_rejected(
    rollback_session: AsyncSession,
) -> None:
    """The foreign key stops a counter being inflated for a dataset we do not
    have in the catalog."""
    with pytest.raises(Exception):  # noqa: B017 - driver-specific IntegrityError
        await record_confirmation(
            "whatever", "00000000-0000-0000-0000-000000000000", session=rollback_session
        )
