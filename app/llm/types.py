"""Value types for the LLM layer.

The model's job is language: turning a question into a structured plan against
candidate datasets it has been shown. It never sees a data row, never performs
arithmetic, and nothing it returns reaches data.gov.in without passing the same
validators that guard the hand-written paths.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from app.compute.types import Aggregation

PlanAction = Literal["query", "clarify", "out_of_scope"]


class PlannerError(RuntimeError):
    """The planner could not produce a usable plan."""


class MissingOpenAIKeyError(RuntimeError):
    """No OPENAI_API_KEY configured."""


class PromptTooLargeError(PlannerError):
    """The assembled prompt exceeds the configured input cap."""


@dataclass(frozen=True)
class TokenUsage:
    """What one call cost, in tokens.

    `reasoning_tokens` are billed and invisible in the output - measured at 192
    of 215 output tokens on a trivial prompt with default effort - so they are
    tracked separately rather than hidden inside the output count.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __str__(self) -> str:
        reasoning = f" ({self.reasoning_tokens} reasoning)" if self.reasoning_tokens else ""
        return f"{self.input_tokens} in, {self.output_tokens} out{reasoning}"


@dataclass(frozen=True)
class Clarification:
    """A question back to the user instead of a guess."""

    question: str
    options: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PreviousTurn:
    """What the last answered turn used, carried into the next one.

    This is what makes a follow-up work. "How does that compare with Odisha?"
    has no topic words of its own; the only way to know it means rainfall is
    to carry the previous turn's dataset and plan forward.
    """

    resource_id: str
    title: str
    question: str
    filters: dict[str, str] = field(default_factory=dict)
    aggregation: dict[str, Any] | None = None


@dataclass(frozen=True)
class Plan:
    """A validated plan. Reaching this type means every column named in it
    exists on the chosen dataset and every operation is one the data supports.
    """

    action: PlanAction
    standalone_question: str
    resource_id: str | None = None
    filters: dict[str, str] = field(default_factory=dict)
    aggregation: Aggregation | None = None
    clarification: Clarification | None = None
    confidence: float = 0.0

    # Provenance, so a surprising answer can be traced to a prompt and a model.
    model: str = ""
    prompt_version: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_actionable(self) -> bool:
        return self.action == "query" and self.resource_id is not None
