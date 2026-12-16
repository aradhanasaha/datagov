"""API tests. The orchestrator is mocked, so these spend nothing."""

import re
import uuid
from typing import Any

import httpx
import pytest
from httpx import ASGITransport

from app.api.ratelimit import RateLimiter, RedisRateLimiter
from app.api.routes import chat as chat_route
from app.api.schemas import to_data_table
from app.compute.types import Aggregation
from app.llm.faithfulness import Figure
from app.llm.types import Clarification, Plan
from app.main import app
from app.orchestrator.types import Source, TurnResult

SESSION = uuid.uuid4()


def _turn(**overrides: Any) -> TurnResult:
    base: dict[str, Any] = {
        "session_id": SESSION,
        "type": "answer",
        "question": "average mandi price in Maharashtra",
        "message_id": 42,
        "answer": "The average mandi price in Maharashtra is 3,084.99.",
        "table": [{"mean": 3084.99}],
        "sources": [Source("rid-1", "Mandi prices", "https://data.gov.in/resource/rid-1")],
        "coverage": "Computed from all 269 rows.",
        "figures": [Figure("3,084.99", 3084.9876, "mean")],
        "answer_verified": True,
        "rows_fetched": 269,
        "latency_ms": 8900,
    }
    base.update(overrides)
    return TurnResult(**base)


@pytest.fixture(autouse=True)
def reset_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh limiter per test, with Redis forced unavailable.

    Unit tests must not depend on a running Redis, and forcing the fallback
    also exercises the degradation path the PRD requires: a dead cache costs
    accuracy across workers, never the limit itself.
    """

    async def no_redis(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr("app.cache.redis_cache.incr_window", no_redis)
    chat_route._limiter = RedisRateLimiter(per_minute=20)


@pytest.fixture
async def client() -> Any:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _patch_orchestrator(monkeypatch: pytest.MonkeyPatch, turn: TurnResult) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def fake(question: str, session_id: Any = None, settings: Any = None) -> TurnResult:
        seen["question"] = question
        seen["session_id"] = session_id
        return turn

    monkeypatch.setattr(chat_route, "answer_question", fake)
    return seen


# --- table conversion ------------------------------------------------------


def test_rows_become_columns_and_rows() -> None:
    table = to_data_table([{"state": "Punjab", "mean": 1.5}], truncated=False)
    assert table is not None
    assert table.columns == ["state", "mean"]
    assert table.rows == [["Punjab", 1.5]]


def test_a_key_missing_from_the_first_row_is_not_lost() -> None:
    """Column order follows first appearance ACROSS rows, not the first row."""
    table = to_data_table([{"a": 1}, {"a": 2, "b": 3}], truncated=False)
    assert table is not None
    assert table.columns == ["a", "b"]
    assert table.rows == [[1, None], [2, 3]]


def test_no_rows_means_no_table() -> None:
    assert to_data_table([], truncated=False) is None


# --- POST /v1/chat ---------------------------------------------------------


async def test_a_question_returns_the_prd_shape(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_orchestrator(monkeypatch, _turn())
    response = await client.post("/v1/chat", json={"message": "average mandi price?"})
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "answer"
    assert body["message_id"] == 42
    assert body["data"]["columns"] == ["mean"]
    assert body["sources"][0]["url"].endswith("rid-1")
    assert body["latency_ms"] == 8900


async def test_exact_values_travel_for_the_tooltip(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_orchestrator(monkeypatch, _turn())
    body = (await client.post("/v1/chat", json={"message": "q"})).json()
    assert body["figures"][0]["display"] == "3,084.99"
    assert body["figures"][0]["exact"] == pytest.approx(3084.9876)


async def test_an_unverified_answer_is_flagged(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client needs to know a templated summary replaced the prose."""
    _patch_orchestrator(monkeypatch, _turn(answer_verified=False))
    body = (await client.post("/v1/chat", json={"message": "q"})).json()
    assert body["answer_verified"] is False


async def test_a_clarification_is_returned(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_orchestrator(
        monkeypatch,
        _turn(
            type="clarification",
            answer=None,
            table=[],
            clarification=Clarification("Which year?", ["2019", "2020"]),
        ),
    )
    body = (await client.post("/v1/chat", json={"message": "q"})).json()
    assert body["type"] == "clarification"
    assert body["clarification"]["options"] == ["2019", "2020"]
    assert body["data"] is None


async def test_a_failed_turn_is_200_with_type_error(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request was fine; the turn failed. The orchestrator logged it."""
    _patch_orchestrator(monkeypatch, _turn(type="error", answer=None, table=[]))
    response = await client.post("/v1/chat", json={"message": "q"})
    assert response.status_code == 200
    assert response.json()["type"] == "error"


async def test_the_session_id_is_passed_through(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_orchestrator(monkeypatch, _turn())
    sid = str(uuid.uuid4())
    await client.post("/v1/chat", json={"message": "q", "session_id": sid})
    assert str(seen["session_id"]) == sid


# --- input validation ------------------------------------------------------


async def test_an_empty_message_is_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat", json={"message": ""})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_input"


async def test_an_overlong_message_is_rejected(client: httpx.AsyncClient) -> None:
    """The PRD's 1,000-character cap, which also caps prompt cost."""
    response = await client.post("/v1/chat", json={"message": "x" * 1001})
    assert response.status_code == 400


async def test_a_malformed_session_id_is_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat", json={"message": "q", "session_id": "nope"})
    assert response.status_code == 400


async def test_every_error_carries_a_request_id(client: httpx.AsyncClient) -> None:
    body = (await client.post("/v1/chat", json={"message": ""})).json()
    assert body["error"]["request_id"]
    assert set(body["error"]) == {"code", "message", "request_id"}


async def test_the_request_id_is_echoed_in_a_header(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_orchestrator(monkeypatch, _turn())
    response = await client.post("/v1/chat", json={"message": "q"})
    assert response.headers["X-Request-ID"]


async def test_a_supplied_request_id_is_kept(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_orchestrator(monkeypatch, _turn())
    response = await client.post(
        "/v1/chat", json={"message": "q"}, headers={"X-Request-ID": "abc123"}
    )
    assert response.headers["X-Request-ID"] == "abc123"


# --- rate limiting ---------------------------------------------------------


async def test_the_rate_limit_rejects_with_429(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_orchestrator(monkeypatch, _turn())
    chat_route._limiter = RedisRateLimiter(per_minute=2)
    assert (await client.post("/v1/chat", json={"message": "q"})).status_code == 200
    assert (await client.post("/v1/chat", json={"message": "q"})).status_code == 200
    third = await client.post("/v1/chat", json={"message": "q"})
    assert third.status_code == 429
    assert third.json()["error"]["code"] == "rate_limited"


def test_a_rejected_attempt_does_not_extend_the_window() -> None:
    """Otherwise a client hammering the endpoint never recovers."""
    limiter = RateLimiter(per_minute=1, window_seconds=60)
    assert limiter.check("ip", now=0.0)[0] is True
    assert limiter.check("ip", now=1.0)[0] is False
    assert limiter.check("ip", now=2.0)[0] is False
    assert limiter.check("ip", now=61.0)[0] is True


def test_clients_are_limited_independently() -> None:
    limiter = RateLimiter(per_minute=1)
    assert limiter.check("a", now=0.0)[0] is True
    assert limiter.check("b", now=0.0)[0] is True
    assert limiter.check("a", now=0.0)[0] is False


def test_a_rejection_says_when_to_retry() -> None:
    limiter = RateLimiter(per_minute=1, window_seconds=60)
    limiter.check("ip", now=0.0)
    allowed, retry_after = limiter.check("ip", now=10.0)
    assert allowed is False
    assert 0 < retry_after <= 61


# --- health ----------------------------------------------------------------


async def test_healthz_touches_no_dependencies(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# --- one error shape, everywhere -------------------------------------------


async def test_an_unmatched_route_uses_the_same_error_shape(
    client: httpx.AsyncClient,
) -> None:
    """Starlette's default is {"detail": "Not Found"}, which would make the
    claim that every error looks the same false."""
    response = await client.get("/v1/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "not_found"


async def test_a_wrong_method_uses_the_same_error_shape(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/v1/chat")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


# --- the review page -------------------------------------------------------


async def test_the_chat_page_is_served(client: httpx.AsyncClient) -> None:
    response = await client.get("/")
    assert response.status_code == 200
    assert "<!doctype html>" in response.text.lower()


async def test_the_session_review_page_is_served(client: httpx.AsyncClient) -> None:
    response = await client.get("/sessions")
    assert response.status_code == 200
    assert "test sessions" in response.text.lower()


async def test_clarification_options_are_buttons_not_a_list(
    client: httpx.AsyncClient,
) -> None:
    """Printed as text they dead-end a session: the tester must retype the
    question at exactly the moment we want to see what they would do.

    The assertion reads the served MODULE, not the page. The chat behaviour
    moved out of an inline <script> and into /static/js/chat.js; asserting on
    the page would now pass for a page that loads nothing at all.
    """
    module = await client.get("/static/js/chat.js")
    assert module.status_code == 200
    assert "data-option" in module.text
    assert 'class="option"' in module.text


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("/", "/static/js/app.js"),
        ("/sandbox", "/static/js/app.js"),
        ("/sessions", "/static/js/sessions.js"),
    ],
)
async def test_a_page_loads_the_module_that_makes_it_work(
    client: httpx.AsyncClient, path: str, module: str
) -> None:
    """A page whose behaviour lives in a module is inert without it.

    Nothing else notices: the HTML still renders, every element is still
    there, and the page simply does nothing when clicked. This asserts the
    reference exists AND that the file behind it is actually served, because
    a typo'd src is a 404 the page does not report.
    """
    page = (await client.get(path)).text
    assert f'src="{module}"' in page
    for asset in (module, "/static/css/app.css"):
        assert (await client.get(asset)).status_code == 200, asset


async def test_every_module_the_entry_point_imports_is_served(
    client: httpx.AsyncClient,
) -> None:
    """A bad import path in app.js breaks the whole app, silently.

    The browser logs it to a console nobody has open and every button stops
    working. The entry point is the one file where that cannot be caught by
    noticing one feature is dead.
    """
    entry = (await client.get("/static/js/app.js")).text
    imports = re.findall(r'import\s+"\./([^"]+)"', entry)
    assert imports, "app.js imports nothing - the app would be inert"
    for name in imports:
        assert (await client.get(f"/static/js/{name}")).status_code == 200, name


async def test_the_chat_and_the_sandbox_are_one_document(
    client: httpx.AsyncClient,
) -> None:
    """Both views in one document is what makes them stateful.

    Two documents would mean a page load on every switch, which destroys the
    chat log and the sandbox's loaded schema. If these ever become separate
    pages again, the state survives only if somebody also wrote the
    serializing and restoring that this layout exists to avoid - so the two
    facts are asserted together.
    """
    for path in ("/", "/sandbox"):
        page = (await client.get(path)).text
        assert 'id="view-chat"' in page, path
        assert 'id="view-sandbox"' in page, path
        # The rail switches views; it must not navigate.
        assert 'data-view="chat"' in page, path
        assert 'data-view="sandbox"' in page, path

    # The same bytes, so the deep link cannot drift from the app.
    assert (await client.get("/")).text == (await client.get("/sandbox")).text


async def test_the_sessions_page_is_not_in_the_rail(client: httpx.AsyncClient) -> None:
    """It is an instrument for reading ratings, not a third view.

    It stays reachable - from the chat topbar and by URL - because it is how
    anyone checks whether a test session was recorded at all.
    """
    app_page = (await client.get("/")).text
    assert 'data-label="Sessions"' not in app_page
    assert 'href="/sessions"' in app_page
    assert (await client.get("/sessions")).status_code == 200


# --- the handoff a chat answer makes to the sandbox -------------------------


def _plan(**overrides: Any) -> Plan:
    base: dict[str, Any] = {
        "action": "query",
        "standalone_question": "average mandi price in Maharashtra",
        "resource_id": "rid-1",
        "filters": {"state": "Maharashtra"},
        "aggregation": Aggregation(op="mean", column="modal_price", group_by=["commodity"]),
    }
    base.update(overrides)
    return Plan(**base)


async def test_an_answer_carries_the_computation_that_produced_it(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sandbox needs the FILTERS, not just the dataset.

    Opening the dataset without them fetches a different set of rows, so the
    figure shown beside them is not the one the answer quoted - which reads as
    the engine contradicting itself rather than as a missing filter.
    """
    _patch_orchestrator(monkeypatch, _turn(plan=_plan()))
    body = (await client.post("/v1/chat", json={"message": "x"})).json()

    assert body["plan"] == {
        "resource_id": "rid-1",
        "op": "mean",
        "column": "modal_price",
        "group_by": ["commodity"],
        "filters": {"state": "Maharashtra"},
    }


async def test_a_turn_that_reached_no_dataset_offers_nothing_to_inspect(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clarification has no resource_id, so there is nothing to open.

    The client hides the inspect button on a null plan; an inspect link that
    opens an empty sandbox is worse than no link, because it looks like the
    sandbox failed.
    """
    _patch_orchestrator(monkeypatch, _turn(type="clarification", plan=_plan(resource_id=None)))
    assert (await client.post("/v1/chat", json={"message": "x"})).json()["plan"] is None


async def test_a_turn_with_no_plan_at_all_offers_nothing_to_inspect(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Out of scope never reached the planner, so there is no plan to carry."""
    _patch_orchestrator(monkeypatch, _turn(type="out_of_scope", plan=None))
    assert (await client.post("/v1/chat", json={"message": "x"})).json()["plan"] is None


async def test_a_plan_with_no_aggregation_is_still_a_plan(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Show me the rows is a real request, and the filters still matter."""
    _patch_orchestrator(monkeypatch, _turn(plan=_plan(aggregation=None)))
    plan = (await client.post("/v1/chat", json={"message": "x"})).json()["plan"]

    assert plan["op"] == "none"
    assert plan["column"] is None
    assert plan["group_by"] == []
    assert plan["filters"] == {"state": "Maharashtra"}
