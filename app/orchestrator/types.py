"""Value types for a single conversational turn."""

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from app.llm.faithfulness import Figure
from app.llm.types import Clarification, Plan, PreviousTurn, TokenUsage

TurnType = Literal["answer", "clarification", "out_of_scope", "error"]

# Re-exported so callers import one module.
__all__ = ["PreviousTurn", "QueryRewrite", "Source", "TurnResult", "TurnType"]


@dataclass(frozen=True)
class Source:
    """The dataset an answer came from."""

    resource_id: str
    title: str
    url: str


@dataclass(frozen=True)
class QueryRewrite:
    """A COL rewrite that beat the original search, as the user should see it.

    `asked` is what the person's words resolved to; `used` is what was
    actually searched. Both travel to the client because the substitution is
    material: the answer below is about `used`, not about `asked`.
    """

    asked: list[str] = field(default_factory=list)
    used: list[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass(frozen=True)
class TurnResult:
    """Everything one turn produced, including when it failed."""

    session_id: uuid.UUID
    type: TurnType
    question: str
    message_id: int | None = None

    answer: str | None = None
    table: list[dict[str, Any]] = field(default_factory=list)
    truncated_table: bool = False
    sources: list[Source] = field(default_factory=list)
    coverage: str = ""
    figures: list[Figure] = field(default_factory=list)
    clarification: Clarification | None = None

    plan: Plan | None = None
    # Set only when the COL rewrote a failed query and the rewrite won. The
    # person is told their words found nothing and which were used instead:
    # an answer built on different words than the ones asked is a different
    # answer, and hiding the substitution is the dishonest version of a
    # fallback.
    rewrite: QueryRewrite | None = None
    answer_verified: bool = False
    rows_fetched: int = 0
    cache_hit: bool = False
    latency_ms: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    error: str | None = None

    @property
    def is_answer(self) -> bool:
        return self.type == "answer"
