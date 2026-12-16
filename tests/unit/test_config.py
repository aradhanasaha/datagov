"""Checks on the settings themselves."""

from app.config import REASONING_EFFORTS, get_settings


def test_configured_reasoning_efforts_are_values_the_api_accepts() -> None:
    """`minimal` was valid for gpt-5-nano and is not for gpt-5.4-nano.

    When the model was swapped, the answerer kept sending `minimal`, the API
    rejected EVERY answer call with a 400, and nobody could get an answer out
    of the running app - while the eval went on reporting healthy retrieval
    and planning numbers, because `--stage plan` never calls the answerer.

    Reasoning effort is model-specific vocabulary, so this is the cheap check
    that was missing: a value the model would reject fails here instead of
    failing every request in production.
    """
    settings = get_settings()
    assert settings.planner_reasoning_effort in REASONING_EFFORTS
    assert settings.answerer_reasoning_effort in REASONING_EFFORTS
