"""Live planner tests. These SPEND MONEY, so they are opt-in.

    RUN_LLM_TESTS=1 py -3.12 -m pytest tests/integration/test_planner_live.py

Without that variable they skip, so the ordinary suite stays free. Each test
below is one call of roughly 1,200-2,700 input tokens.
"""

import os

import pytest

from app.config import get_settings
from app.llm.planner import dry_run, plan_query
from app.search.service import search
from app.search.types import SearchRequest

pytestmark = pytest.mark.integration


@pytest.fixture
def llm_enabled() -> None:
    if not os.environ.get("RUN_LLM_TESTS"):
        pytest.skip("set RUN_LLM_TESTS=1 to run tests that spend money")
    if not get_settings().openai_api_key:
        pytest.skip("OPENAI_API_KEY not set")


async def _candidates(terms: list[str], state: str | None = None):  # type: ignore[no-untyped-def]
    result = await search(SearchRequest(topic_terms=terms, prefer_state=state, limit=5))
    return result.candidates


async def test_dry_run_costs_nothing_and_stays_under_the_cap() -> None:
    """Needs no key: the point is to see a prompt's size before paying for it."""
    candidates = await _candidates(["mandi", "price"])
    estimate = dry_run("What is the average modal price of maize in Punjab?", candidates)
    assert 0 < estimate < get_settings().llm_max_input_tokens


async def test_plans_a_concrete_question(llm_enabled: None) -> None:
    candidates = await _candidates(["mandi", "price"])
    plan = await plan_query("What is the average modal price of maize in Punjab?", candidates)

    assert plan.action in ("query", "clarify", "out_of_scope")
    if plan.action == "query":
        # Reaching here means validation passed: every column named exists on
        # the chosen dataset and the aggregation suits its types.
        assert plan.resource_id in {c.resource_id for c in candidates}
        assert plan.aggregation is not None
    assert plan.usage.input_tokens > 0
    assert plan.model and plan.prompt_version


async def test_an_unanswerable_question_is_out_of_scope(llm_enabled: None) -> None:
    """A wrong dataset is worse than an honest no."""
    candidates = await _candidates(["mandi", "price"])
    plan = await plan_query("What is the tallest mountain in Nepal?", candidates)
    assert plan.action == "out_of_scope"
    assert not plan.is_actionable


async def test_no_candidates_short_circuits_without_calling_the_api() -> None:
    """Spends nothing: there is nothing to plan against."""
    plan = await plan_query("anything at all", [])
    assert plan.action == "out_of_scope"
    assert plan.usage.total_tokens == 0
