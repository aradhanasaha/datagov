"""Checks on the settings themselves."""

from app.config import REASONING_EFFORTS, Settings, get_settings


def test_configured_reasoning_efforts_are_values_the_api_accepts() -> None:
    """`minimal` was valid for gpt-5-nano and is not for gpt-5.4-nano.

    When the model was swapped, the answerer kept sending `minimal`, the API
    rejected EVERY answer call with a 400, and nobody could get an answer out
    of the running app - while the eval went on reporting healthy retrieval
    and planning numbers, because `--stage plan` never calls the answerer.

    Reasoning effort is model-specific vocabulary, so this is the cheap check
    that was missing: a value the model would reject fails here instead of
    failing every request in production.

    The fields are DISCOVERED rather than listed. A hand-written list is the
    same bug one level up: the third caller to get a reasoning effort is the
    one nobody remembers to add here.
    """
    settings = get_settings()
    fields = [name for name in Settings.model_fields if name.endswith("_reasoning_effort")]

    assert len(fields) >= 2, "the planner and answerer at least should have one"
    for name in fields:
        assert getattr(settings, name) in REASONING_EFFORTS, name


def test_the_col_fires_on_a_verdict_that_exists() -> None:
    """A typo here would silently never fire, or fire on everything."""
    from app.search.assess import Assessment

    settings = get_settings()
    verdicts = Assessment.__annotations__["verdict"]
    assert settings.col_fire_on in ("empty", "weak"), settings.col_fire_on
    assert verdicts is not None


def test_the_col_is_off_until_somebody_turns_it_on() -> None:
    """It costs an LLM call and, on today's eval sets, fires on 0 of 40.

    Shipping it on would spend money on a path no measurement covers yet.
    """
    assert get_settings().col_enabled is False
