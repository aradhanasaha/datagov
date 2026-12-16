"""The chat orchestration layer: one query rewrite, when retrieval failed.

WHERE THIS SITS, AND WHY IT CANNOT TAKE OVER
--------------------------------------------
Deterministic search runs first, always. This runs only on what that could
not answer, and it is held to six constraints that keep ranking in the
deterministic layer where it was built:

1. IT RUNS SECOND. A hopeless question costs no LLM call, because the
   assessment that triggers this is computed from signals search already
   produced.

2. IT EMITS TERMS, NOT RESULTS. It cannot rank, cannot pick a resource_id,
   cannot set a filter. The rewritten terms go back through the SAME
   search() - same BM25, same IDF table, same coverage floor, same state and
   confirmation boosts. The model gets a vote on vocabulary; the scoring
   still decides which dataset wins.

3. ITS VOCABULARY IS VALIDATED AGAINST THE INDEX. Every proposed term is
   resolved through the same to_tsvector the documents were indexed with and
   kept only if `term_df` has it. The model cannot invent words - it can only
   map onto the 44,482 terms the catalog demonstrably contains. This is the
   line between assisting retrieval and replacing it.

4. ONE ATTEMPT. No loop and no re-search cycle. Cost is bounded at exactly
   one extra call on the failure path.

5. THE REWRITE MUST WIN ON THE DETERMINISTIC SCOREBOARD. If the new result is
   not better by relaxation level and coverage, it is discarded and the
   original stands. The model can improve retrieval as the existing scoring
   judges it, or be ignored.

6. IT IS OFF BY DEFAULT AND SAYS WHAT IT DID. `col_enabled` gates it, and the
   terms it tried travel back to the caller so the person sees that their
   words found nothing and which words were used instead.
"""

import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.llm.client import load_prompt, structured_call
from app.llm.types import TokenUsage
from app.search.service import resolve_known_terms

logger = logging.getLogger(__name__)

PROMPT_VERSION = "col_v1"

# More than this and the model is padding. Every term is ANDed before
# relaxation starts, so a long list searches for nothing and then relaxes its
# way back to the same place, one query at a time.
MAX_TERMS = 6

REWRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["terms", "rewritable", "reasoning"],
    "properties": {
        "terms": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2 to 6 lowercase search terms, or [] when no rewrite would help",
        },
        "rewritable": {
            "type": "boolean",
            "description": "false when the original words are already the right words",
        },
        "reasoning": {"type": "string"},
    },
}


class Rewrite:
    """What the COL proposed, and what survived validation.

    `terms` is what will actually be searched: the model's proposal with
    every word the catalog has never indexed removed. `unknown` is what was
    removed, kept so the logs can show the model reaching for vocabulary the
    catalog does not have.
    """

    __slots__ = (
        "terms",
        "unknown",
        "proposed",
        "reasoning",
        "usage",
        "declined",
        "prompt_version",
    )

    def __init__(
        self,
        terms: list[str],
        unknown: list[str],
        proposed: list[str],
        reasoning: str,
        usage: TokenUsage,
        declined: bool = False,
    ) -> None:
        self.terms = terms
        self.unknown = unknown
        self.proposed = proposed
        self.reasoning = reasoning
        self.usage = usage
        # True when the model said no different words would help. It still
        # cost a call, which is why this is a Rewrite carrying usage rather
        # than a None that loses it.
        self.declined = declined
        self.prompt_version = PROMPT_VERSION

    @property
    def is_usable(self) -> bool:
        """At least two known words, or the AND query has nothing to stand on.

        One surviving term is not a rewrite - it is the coverage floor's
        definition of too little to go on, and searching for it would return
        the broadest possible result set dressed up as an answer.
        """
        return len(self.terms) >= 2

    def __repr__(self) -> str:
        return f"Rewrite(terms={self.terms!r}, unknown={self.unknown!r})"


async def rewrite_query(
    question: str,
    terms_tried: list[str],
    session: AsyncSession,
    settings: Settings | None = None,
) -> Rewrite:
    """One rewrite attempt. Always returns, because the call always costs.

    A declined rewrite comes back with `declined=True` and no terms rather
    than as None: the model was asked, tokens were spent, and a path that
    drops them makes the turn under-report what it cost.

    `terms_tried` is shown to the model so it does not propose them back; a
    rewrite identical to the failed query costs a second search for nothing.
    """
    settings = settings or get_settings()

    user_input = (
        f"Question: {question}\n"
        f"Words already tried, which found nothing usable: {', '.join(terms_tried) or '(none)'}"
    )

    response = await structured_call(
        instructions=load_prompt(PROMPT_VERSION),
        user_input=user_input,
        schema=REWRITE_SCHEMA,
        schema_name="rewrite",
        reasoning_effort=settings.col_reasoning_effort,
        settings=settings,
    )

    data = response.data
    reasoning = str(data.get("reasoning") or "")

    if not data.get("rewritable"):
        logger.info("col declined to rewrite: %s", reasoning)
        return Rewrite([], [], [], reasoning, response.usage, declined=True)

    proposed = [str(t).strip().casefold() for t in (data.get("terms") or []) if str(t).strip()]
    proposed = proposed[:MAX_TERMS]
    if not proposed:
        return Rewrite([], [], [], reasoning, response.usage, declined=True)

    # CONSTRAINT 3. The model proposes freely; the index decides what exists.
    known, unknown = await resolve_known_terms(session, proposed)
    if unknown:
        logger.info("col proposed %s terms the catalog does not index: %s", len(unknown), unknown)

    return Rewrite(
        terms=known,
        unknown=unknown,
        proposed=proposed,
        reasoning=reasoning,
        usage=response.usage,
    )
