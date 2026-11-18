"""Tests for the /lists client. All HTTP is mocked; no live calls."""

import httpx
import pytest
import respx

from app.catalog.ogd_lists import OgdListsClient, OgdListsError, build_http_client
from app.config import Settings

LISTS_URL = "https://api.data.gov.in/lists"


def _settings(**overrides: object) -> Settings:
    base = {
        "database_url": "postgresql+asyncpg://x/y",
        "datagov_api_key": None,
        "ogd_lists_base_url": LISTS_URL,
        "ogd_lists_page_size": 2,
        "ogd_timeout_seconds": 5.0,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _page(total: int, ids: list[str]) -> dict[str, object]:
    return {
        "message": "Resource lists",
        "version": "2.2.0",
        "status": "ok",
        "total": total,
        "count": len(ids),
        "records": [{"index_name": i, "title": f"Dataset {i}"} for i in ids],
    }


async def _collect(client: OgdListsClient, **kwargs: object) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    async for _total, records in client.iter_pages(**kwargs):  # type: ignore[arg-type]
        out.extend(records)
    return out


@respx.mock
async def test_total_available_reads_the_envelope() -> None:
    respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json=_page(162446, [])))
    async with httpx.AsyncClient() as http:
        assert await OgdListsClient(http, _settings()).total_available() == 162446


@respx.mock
async def test_iter_pages_walks_until_total_is_reached() -> None:
    route = respx.get(LISTS_URL)
    route.side_effect = [
        httpx.Response(200, json=_page(4, ["a", "b"])),
        httpx.Response(200, json=_page(4, ["c", "d"])),
    ]
    async with httpx.AsyncClient() as http:
        records = await _collect(OgdListsClient(http, _settings()))
    assert [r["index_name"] for r in records] == ["a", "b", "c", "d"]
    assert route.call_count == 2


@respx.mock
async def test_iter_pages_stops_on_an_empty_page_even_if_total_lies() -> None:
    """`total` claims far more than the endpoint will serve; an empty page
    must end the loop rather than spin forever."""
    route = respx.get(LISTS_URL)
    route.side_effect = [
        httpx.Response(200, json=_page(9999, ["a", "b"])),
        httpx.Response(200, json=_page(9999, [])),
    ]
    async with httpx.AsyncClient() as http:
        records = await _collect(OgdListsClient(http, _settings()))
    assert len(records) == 2
    assert route.call_count == 2


@respx.mock
async def test_max_records_bounds_the_run() -> None:
    route = respx.get(LISTS_URL)
    route.side_effect = [httpx.Response(200, json=_page(100, ["a", "b"]))]
    async with httpx.AsyncClient() as http:
        records = await _collect(OgdListsClient(http, _settings()), max_records=2)
    assert len(records) == 2
    assert route.call_count == 1


@respx.mock
async def test_max_records_shrinks_the_final_page_request() -> None:
    route = respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json=_page(100, ["a"])))
    async with httpx.AsyncClient() as http:
        await _collect(OgdListsClient(http, _settings()), max_records=1)
    assert route.calls[0].request.url.params["limit"] == "1"


@respx.mock
async def test_api_key_is_sent_only_when_configured() -> None:
    route = respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json=_page(1, [])))
    async with httpx.AsyncClient() as http:
        await OgdListsClient(http, _settings()).total_available()
        assert "api-key" not in route.calls[0].request.url.params

        await OgdListsClient(http, _settings(datagov_api_key="secret")).total_available()
        assert route.calls[1].request.url.params["api-key"] == "secret"


@respx.mock
async def test_junk_filters_are_always_applied() -> None:
    route = respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json=_page(1, [])))
    async with httpx.AsyncClient() as http:
        await OgdListsClient(http, _settings()).total_available()
    params = route.calls[0].request.url.params
    assert params["filters[active]"] == "1"
    assert params["notfilters[source]"] == "visualize.data.gov.in"
    assert params["format"] == "json"


@respx.mock
async def test_retries_then_succeeds_after_a_server_error() -> None:
    route = respx.get(LISTS_URL)
    route.side_effect = [
        httpx.Response(502, text="bad gateway"),
        httpx.Response(200, json=_page(1, ["a"])),
    ]
    async with httpx.AsyncClient() as http:
        records = await _collect(OgdListsClient(http, _settings()))
    assert [r["index_name"] for r in records] == ["a"]
    assert route.call_count == 2


@respx.mock
async def test_non_dict_records_are_dropped() -> None:
    payload = _page(1, ["a"])
    payload["records"] = [*payload["records"], "junk", None]  # type: ignore[list-item]
    respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json=payload))
    async with httpx.AsyncClient() as http:
        records = await _collect(OgdListsClient(http, _settings()))
    assert len(records) == 1


@respx.mock
async def test_malformed_records_field_raises() -> None:
    respx.get(LISTS_URL).mock(
        return_value=httpx.Response(200, json={"total": 1, "records": {"not": "a list"}})
    )
    async with httpx.AsyncClient() as http:
        with pytest.raises(OgdListsError):
            await _collect(OgdListsClient(http, _settings()))


@respx.mock
async def test_missing_records_key_is_treated_as_an_empty_page() -> None:
    respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json={"total": 5}))
    async with httpx.AsyncClient() as http:
        records = await _collect(OgdListsClient(http, _settings()))
    assert records == []


def test_build_http_client_overrides_the_default_user_agent() -> None:
    """data.gov.in hangs on httpx's default UA, so the factory must replace it."""
    client = build_http_client(_settings())
    try:
        ua = client.headers["User-Agent"]
        assert "httpx" not in ua.lower()
        assert ua == "datagov-chat/0.1"
        assert client.headers["Accept"] == "application/json"
    finally:
        pass


@respx.mock
async def test_requests_carry_the_overridden_user_agent() -> None:
    route = respx.get(LISTS_URL).mock(return_value=httpx.Response(200, json=_page(1, [])))
    async with build_http_client(_settings()) as http:
        await OgdListsClient(http, _settings()).total_available()
    assert route.calls[0].request.headers["User-Agent"] == "datagov-chat/0.1"
