"""The sandbox endpoints, against the seeded test database.

The point of these tests is that the sandbox is NOT a second implementation.
It composes load_schema -> validate_request -> validate_aggregation ->
fetch_rows -> compute, the same chain and the same validators the chat path
uses after planning. So what is asserted here is mostly that the guards still
fire when a human drives instead of the planner: a sandbox that accepted a
text column for a mean, or a column the dataset does not have, would be a
hole straight through the validation the whole project leans on.

Fetching is not exercised here - that needs data.gov.in and is covered by the
fetch tests. Everything asserted below happens BEFORE any network call, which
is the point: a mistake costs nothing.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.routes import sandbox as sandbox_route
from app.main import app
from app.ogd_client.fetch import FetchResult

pytestmark = pytest.mark.integration

# A resource in tests/fixtures/catalog.json.
RAINFALL = "8e0bd482-4aba-4d99-9cb9-ff124f6f1c2f"


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _stub(result: FetchResult) -> object:
    """Stand in for fetch_rows, ignoring every argument it is given."""

    async def fake(*args: object, **kwargs: object) -> FetchResult:
        return result

    return fake


async def test_schema_lists_columns_with_their_types() -> None:
    async with await _client() as client:
        response = await client.get(f"/v1/datasets/{RAINFALL}")
    assert response.status_code == 200
    body = response.json()
    assert body["resource_id"] == RAINFALL
    assert body["columns"], "a dataset with no columns cannot be driven by hand"
    assert body["source_url"].endswith(RAINFALL)


async def test_numeric_columns_are_marked_so_the_ui_can_offer_them() -> None:
    """`keyword` holds text even when it looks like numbers, so the UI has to
    be told which columns an aggregation may legally use."""
    async with await _client() as client:
        body = (await client.get(f"/v1/datasets/{RAINFALL}")).json()
    numeric = [c for c in body["columns"] if c["numeric"]]
    assert numeric, "no numeric column found, so nothing could be aggregated"
    assert all(c["type"] != "keyword" for c in numeric)


async def test_plumbing_columns_are_hidden_but_not_rejected() -> None:
    """document_id is useless advice and perfectly valid to filter on."""
    async with await _client() as client:
        body = (await client.get(f"/v1/datasets/{RAINFALL}")).json()
    by_id = {c["id"]: c for c in body["columns"]}
    if "document_id" in by_id:
        assert by_id["document_id"]["suggestable"] is False


async def test_an_unknown_dataset_is_a_404() -> None:
    async with await _client() as client:
        response = await client.get("/v1/datasets/not-a-real-resource-id")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_dataset"


# --- the guards, which are the real subject of this file -------------------


async def test_a_text_column_cannot_be_averaged() -> None:
    """Rejected before any network call, naming the columns that would work."""
    async with await _client() as client:
        body = (await client.get(f"/v1/datasets/{RAINFALL}")).json()
        text_column = next(c["id"] for c in body["columns"] if not c["numeric"])
        response = await client.post(
            f"/v1/datasets/{RAINFALL}/aggregate",
            json={"op": "mean", "column": text_column},
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_input"


async def test_a_column_the_dataset_does_not_have_is_rejected() -> None:
    async with await _client() as client:
        response = await client.post(
            f"/v1/datasets/{RAINFALL}/aggregate",
            json={"op": "sum", "column": "no_such_column"},
        )
    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "no_such_column" in message
    assert "available columns" in message


async def test_an_unknown_filter_column_is_rejected() -> None:
    async with await _client() as client:
        response = await client.post(
            f"/v1/datasets/{RAINFALL}/aggregate",
            json={"op": "none", "filters": {"no_such_column": "x"}},
        )
    assert response.status_code == 400


async def test_an_unknown_group_by_column_is_rejected() -> None:
    """group_by goes through the same check as any other column reference."""
    async with await _client() as client:
        body = (await client.get(f"/v1/datasets/{RAINFALL}")).json()
        numeric = next(c["id"] for c in body["columns"] if c["numeric"])
        response = await client.post(
            f"/v1/datasets/{RAINFALL}/aggregate",
            json={"op": "sum", "column": numeric, "group_by": ["no_such_column"]},
        )
    assert response.status_code == 400
    assert "no_such_column" in response.json()["error"]["message"]


# --- the rows a figure was computed from ------------------------------------
#
# The fetch is stubbed, because what is asserted is the shape of the response,
# not data.gov.in. Everything downstream of the stub - validate, compute, the
# rounding - is the real code.


def _fetched(rows: list[dict[str, object]], total: int | None = None) -> FetchResult:
    return FetchResult(
        resource_id=RAINFALL,
        title="Sub-divisional rainfall",
        columns=list(rows[0].keys()) if rows else [],
        rows=rows,
        total_available=total if total is not None else len(rows),
    )


ROWS = [
    {"subdivision": "Kerala", "year": "2001", "annual": 2800.0},
    {"subdivision": "Kerala", "year": "2002", "annual": 2600.0},
    {"subdivision": "Punjab", "year": "2001", "annual": 600.0},
]


async def test_a_grouped_result_carries_the_rows_it_was_computed_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result table and the input table are DIFFERENT tables.

    `mean of annual split by subdivision` produces one row per subdivision;
    the rows it was computed from are every row that survived the filters.
    Showing only the first is what makes a figure unverifiable by eye.
    """
    monkeypatch.setattr(sandbox_route, "fetch_rows", _stub(_fetched(ROWS)))

    async with await _client() as client:
        body = (
            await client.post(
                f"/v1/datasets/{RAINFALL}/aggregate",
                json={"op": "mean", "column": "annual", "group_by": ["subdivision"]},
            )
        ).json()

    # The result: one row per subdivision.
    assert len(body["rows"]) == 2
    # The input: every row that reached pandas, in full.
    assert len(body["input_rows"]) == 3
    assert "annual" in body["input_columns"]
    assert body["input_truncated"] is False


async def test_the_rows_say_when_they_are_only_the_first_of_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A truncated input table must not look like the whole input.

    The computation used every fetched row; only the transport is capped. A
    client that could not tell the difference would report a mean over 200
    rows that was actually taken over thousands.
    """
    many = [dict(ROWS[0], year=str(1900 + i)) for i in range(sandbox_route.MAX_TABLE_ROWS + 5)]
    monkeypatch.setattr(sandbox_route, "fetch_rows", _stub(_fetched(many)))

    async with await _client() as client:
        body = (
            await client.post(
                f"/v1/datasets/{RAINFALL}/aggregate",
                json={"op": "mean", "column": "annual"},
            )
        ).json()

    assert len(body["input_rows"]) == sandbox_route.MAX_TABLE_ROWS
    assert body["input_truncated"] is True
    # ... and the computation still saw all of them.
    assert body["rows_used"] == len(many)


async def test_with_no_calculation_the_result_is_the_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Printing the same rows twice would imply there are two tables."""
    monkeypatch.setattr(sandbox_route, "fetch_rows", _stub(_fetched(ROWS)))

    async with await _client() as client:
        body = (await client.post(f"/v1/datasets/{RAINFALL}/aggregate", json={"op": "none"})).json()

    assert body["rows"] == body["input_rows"]
    assert body["columns"] == body["input_columns"]
