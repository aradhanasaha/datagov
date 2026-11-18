"""Verify that every number in an answer came from the computed result.

The model writes prose. It must not write arithmetic. This module checks that
claim by extracting every number from the answer and matching it against what
the computation actually produced.

Numbers are PRE-ROUNDED to two decimals before the prompt is built, so the
model has nothing to round and nothing to approximate - it copies a figure or
it invents one, and inventing is detectable. The exact value is kept alongside
the rounded one so a UI can show full precision on demand.

A failed check is not a warning. The prose is discarded and replaced with a
templated summary, because an answer that merely warns about a wrong number
still shows the wrong number.
"""

import re
from dataclasses import dataclass
from typing import Any

# Numbers as people write them: 1,234.56  |  -3.2  |  0.75  |  2010
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# Matching tolerance. Not a licence to approximate - it absorbs float
# representation error only (0.1 + 0.2 != 0.3), nothing larger.
EPSILON = 0.005


@dataclass(frozen=True)
class Figure:
    """One number as shown, beside the exact value it was rounded from."""

    display: str
    exact: float
    label: str = ""


def format_number(value: Any) -> str:
    """Render a number the way the answer must write it.

    Whole numbers lose the decimals - "600 markets", not "600.00 markets".
    Values too small to survive two decimals keep four significant figures
    instead, because "0.00" would misreport a real quantity as nothing.
    """
    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        return f"{int(number):,}"
    if round(number, 2) == 0:
        return f"{number:.4g}"
    return f"{round(number, 2):,.2f}"


def extract_numbers(text: str) -> list[float]:
    """Every number appearing in a piece of prose."""
    found: list[float] = []
    for match in _NUMBER.finditer(text or ""):
        try:
            found.append(float(match.group(0).replace(",", "")))
        except ValueError:  # pragma: no cover - regex should prevent this
            continue
    return found


def allowed_numbers(
    table: list[dict[str, Any]],
    extra_sources: list[str],
    counts: list[int],
) -> set[float]:
    """Every number an answer is permitted to contain.

    Three sources, all legitimate:
      * values in the computed table, and any numeric group keys such as a year
      * the coverage counts, so "23 of 29 states" is sayable
      * numbers already present in the question or the dataset title - a year
        the user asked about is not a hallucination
    """
    allowed: set[float] = {float(c) for c in counts}
    for row in table:
        for value in row.values():
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int | float):
                allowed.add(float(value))
                allowed.add(round(float(value), 2))
            elif isinstance(value, str):
                allowed.update(extract_numbers(value))
    for text in extra_sources:
        allowed.update(extract_numbers(text))
    return allowed


def unsupported_numbers(text: str, allowed: set[float]) -> list[float]:
    """Numbers in the prose that no part of the result accounts for."""
    violations: list[float] = []
    for number in extract_numbers(text):
        if any(abs(number - candidate) <= EPSILON for candidate in allowed):
            continue
        violations.append(number)
    return violations


def is_faithful(text: str, allowed: set[float]) -> bool:
    return not unsupported_numbers(text, allowed)
