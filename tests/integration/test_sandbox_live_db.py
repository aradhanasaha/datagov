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

from app.main import app

pytestmark = pytest.mark.integration

# A resource in tests/fixtures/catalog.json.
RAINFALL = "8e0bd482-4aba-4d99-9cb9-ff124f6f1c2f"


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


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
