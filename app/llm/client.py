"""Thin wrapper over the OpenAI Responses API.

Everything here exists to keep spend visible and bounded:

  * input is capped before the call, not after the bill
  * token usage is returned with every response, reasoning tokens separately,
    because they are billed and invisible in the output
  * reasoning effort defaults to minimal - measured, default effort cost 192
    hidden tokens on a prompt whose answer was 23 tokens long

Verified against the live API (2026-11-18): `client.responses.create` with
`text={"format": {"type": "json_schema", ...}}` and
`reasoning={"effort": "minimal"}` both work on SDK 3.55.0.
"""

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from openai import AsyncOpenAI

from app.config import Settings, get_settings
from app.llm.types import MissingOpenAIKeyError, PromptTooLargeError, TokenUsage

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"

# Characters per token, used only to enforce the input cap. Deliberately
# pessimistic: tokenising properly would add a dependency whose encodings do
# not necessarily cover newer models, and a cap that errs toward refusing is
# the safe direction when the budget is small.
CHARS_PER_TOKEN = 3.5


@dataclass(frozen=True)
class LlmResponse:
    """A structured response plus what it cost."""

    data: dict[str, Any]
    usage: TokenUsage
    model: str


@lru_cache
def load_prompt(name: str) -> str:
    """Read a versioned prompt file.

    Prompts live on disk rather than in code so the version used for a given
    answer can be recorded and reproduced.
    """
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt {name!r} not found at {path}")
    return path.read_text(encoding="utf-8")


def estimate_tokens(text: str) -> int:
    """Approximate token count, for the input cap only."""
    return int(len(text) / CHARS_PER_TOKEN) + 1


@lru_cache
def get_client(api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=api_key)


def _usage_from(response: Any) -> TokenUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    details = getattr(usage, "output_tokens_details", None)
    return TokenUsage(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        reasoning_tokens=int(getattr(details, "reasoning_tokens", 0) or 0),
    )


async def structured_call(
    instructions: str,
    user_input: str,
    schema: dict[str, Any],
    schema_name: str,
    reasoning_effort: str,
    settings: Settings | None = None,
) -> LlmResponse:
    """One structured-output call, with the input capped beforehand."""
    settings = settings or get_settings()
    if not settings.openai_api_key:
        raise MissingOpenAIKeyError(
            "OPENAI_API_KEY is not set. Put it in .env (never .env.example, " "which is committed)."
        )

    estimated = estimate_tokens(instructions) + estimate_tokens(user_input)
    if estimated > settings.llm_max_input_tokens:
        raise PromptTooLargeError(
            f"prompt is roughly {estimated:,} tokens, over the "
            f"{settings.llm_max_input_tokens:,} cap. Trim the candidates or "
            "raise llm_max_input_tokens deliberately."
        )

    client = get_client(settings.openai_api_key)
    response = await client.responses.create(
        model=settings.openai_chat_model,
        instructions=instructions,
        input=user_input,
        # cast: the SDK types this as a TypedDict; the shape below is the
        # one verified working against the live API on 2026-11-18.
        text=cast(
            Any,
            {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
        ),
        # cast: effort is a Literal in the SDK, and this is a plain str
        # setting so the model and effort stay configurable from .env.
        reasoning=cast(Any, {"effort": reasoning_effort}),
        timeout=settings.openai_timeout_seconds,
    )

    usage = _usage_from(response)
    logger.info(
        "llm call: model=%s estimated_in=%s actual=%s",
        settings.openai_chat_model,
        estimated,
        usage,
    )

    text = (response.output_text or "").strip()
    if not text:
        raise PromptTooLargeError(
            "the model returned no text; this usually means the output token "
            "budget was consumed by reasoning"
        )
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PromptTooLargeError(f"model returned non-JSON: {text[:200]}") from exc

    return LlmResponse(data=data, usage=usage, model=settings.openai_chat_model)
