"""Tests for the row fetch client. All HTTP mocked; no live calls, no key."""

import httpx
import pytest
import respx

from app.config import Settings
from app.ogd_client.fetch import (
    MissingApiKeyError,
    OgdFetchError,
    fetch_rows,
)
from app.ogd_client.validate import InvalidColumnError, schema_from_fields

RID = "abc-123"
URL = f"https://api.data.gov.in/resource/{RID}"

FIELDS = [
    {"id": "state", "name": "State", "type": "keyword"},
    {"id": "commodity", "name": "Commodity", "type": "keyword"},
    {"id": "modal_price", "name": "Modal Price", "type": "double"},
]


def _schema():  # type: ignore[no-untyped-def]
    return schema_from_fields(RID, "Mandi prices", FIELDS)


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "database_url": "postgresql+asyncpg://x/y",
        "datagov_api_key": "test-key",
        "ogd_timeout_seconds": 5.0,
        # Unit tests are hermetic. With the cache on they reach a real Redis,
        # and the first test's response is served to every later one instead
        # of its own respx mock - seven tests failed exactly that way.
        "cache_enabled": False,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _page(total: int, n: int, start: int = 0) -> dict[str, object]:
    return {
        "status": "ok",
        "total": total,
        "count": n,
        "records": [
            {"state": "Punjab", "commodity": "Maize", "modal_price": 2000 + i}
            for i in range(start, start + n)
        ],
    }


# --- happy path ------------------------------------------------------------


@respx.mock
async def test_single_page_fetch() -> None:
    respx.get(URL).mock(return_value=httpx.Response(200, json=_page(3, 3)))
    result = await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert result.rows_fetched == 3
    assert result.total_available == 3
    assert result.pages == 1
    assert not result.truncated


@respx.mock
async def test_columns_come_from_the_returned_rows() -> None:
    respx.get(URL).mock(return_value=httpx.Response(200, json=_page(1, 1)))
    result = await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert result.columns == ["state", "commodity", "modal_price"]


@respx.mock
async def test_paging_continues_until_total_is_reached() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(200, json=_page(1200, 500, 0)),
        httpx.Response(200, json=_page(1200, 500, 500)),
        httpx.Response(200, json=_page(1200, 200, 1000)),
    ]
    result = await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert result.rows_fetched == 1200
    assert result.pages == 3
    assert not result.truncated


@respx.mock
async def test_max_rows_caps_the_download_and_flags_truncation() -> None:
    respx.get(URL).mock(return_value=httpx.Response(200, json=_page(50_000, 10)))
    result = await fetch_rows(RID, schema=_schema(), settings=_settings(), max_rows=10)
    assert result.rows_fetched == 10
    assert result.truncated
    assert result.total_available == 50_000


@respx.mock
async def test_max_rows_shrinks_the_final_page_request() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_page(9999, 7)))
    await fetch_rows(RID, schema=_schema(), settings=_settings(), max_rows=7)
    assert route.calls[0].request.url.params["limit"] == "7"


@respx.mock
async def test_empty_page_ends_paging_even_if_total_lies() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(200, json=_page(9999, 2)),
        httpx.Response(200, json={"status": "ok", "total": 9999, "records": []}),
    ]
    result = await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert result.rows_fetched == 2
    assert route.call_count == 2


# --- request shape ---------------------------------------------------------


@respx.mock
async def test_filters_are_sent_in_the_bracket_form() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_page(1, 1)))
    await fetch_rows(RID, filters={"state": "Punjab"}, schema=_schema(), settings=_settings())
    assert route.calls[0].request.url.params["filters[state]"] == "Punjab"


@respx.mock
async def test_field_selection_is_comma_joined() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_page(1, 1)))
    await fetch_rows(RID, fields=["state", "modal_price"], schema=_schema(), settings=_settings())
    assert route.calls[0].request.url.params["fields"] == "state,modal_price"


@respx.mock
async def test_the_api_key_is_sent() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_page(1, 1)))
    await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert route.calls[0].request.url.params["api-key"] == "test-key"


@respx.mock
async def test_the_user_agent_workaround_still_applies() -> None:
    """data.gov.in stalls httpx's default UA until timeout."""
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_page(1, 1)))
    await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert "httpx" not in route.calls[0].request.headers["User-Agent"].lower()


# --- failure modes ---------------------------------------------------------


async def test_missing_api_key_fails_before_any_call() -> None:
    with pytest.raises(MissingApiKeyError) as exc:
        await fetch_rows(RID, schema=_schema(), settings=_settings(datagov_api_key=None))
    assert ".env.example" in str(exc.value)


@respx.mock
async def test_invalid_filter_is_rejected_without_calling_the_api() -> None:
    """The whole point: the API would answer 200 with zero rows."""
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_page(1, 1)))
    with pytest.raises(InvalidColumnError):
        await fetch_rows(RID, filters={"nosuchcol": "x"}, schema=_schema(), settings=_settings())
    assert route.call_count == 0


@respx.mock
async def test_retries_then_succeeds_after_a_server_error() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(502, text="bad gateway"),
        httpx.Response(200, json=_page(1, 1)),
    ]
    result = await fetch_rows(RID, schema=_schema(), settings=_settings())
    assert result.rows_fetched == 1
    assert route.call_count == 2


@respx.mock
async def test_malformed_records_raises() -> None:
    respx.get(URL).mock(
        return_value=httpx.Response(200, json={"total": 1, "records": "not a list"})
    )
    with pytest.raises(OgdFetchError):
        await fetch_rows(RID, schema=_schema(), settings=_settings())


@respx.mock
async def test_a_genuine_empty_result_is_not_an_error() -> None:
    """Zero rows from a VALID filter is real data, not a failure."""
    respx.get(URL).mock(
        return_value=httpx.Response(200, json={"status": "ok", "total": 0, "records": []})
    )
    result = await fetch_rows(
        RID, filters={"state": "Nowhere"}, schema=_schema(), settings=_settings()
    )
    assert result.rows_fetched == 0
    assert result.total_available == 0
    assert not result.truncated
