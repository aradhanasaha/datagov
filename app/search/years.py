"""Extract the period a dataset covers from its title.

DISPLAY ONLY. Nothing here feeds the ranking. 20% of the catalog belongs to
families whose titles differ only by a year ("Air Quality ... 2015 / 2016 /
2017"), so showing the period is what lets a user tell those apart.

Why the title and not `updated_at_src`: in 42.3% of those year-variant families
every edition was uploaded on the SAME day, so the metadata timestamp cannot
separate them. The year that matters is the period the data covers, which lives
in the title - present on 94.6% of the catalog.
"""

import re
from dataclasses import dataclass

# A full year, 1900-2099. The 19/20 prefix keeps plain large numbers like
# "5000 MW" out, though a genuine "2000 MW" would still slip through - acceptable
# noise for a display-only field.
_FULL_YEAR = re.compile(r"\b(19|20)\d{2}\b")

# Indian fiscal / range shorthand: "2022-23", "2008-09", "2014–15".
# The second group is a two-digit continuation of the first year, NOT a
# standalone year, so "2022-23" means 2022 to 2023 rather than 22 to 23.
_SHORT_RANGE = re.compile(r"\b((?:19|20)\d{2})\s*[-/–—]\s*(\d{2})\b")

_MIN_YEAR = 1900
_MAX_YEAR = 2099


@dataclass(frozen=True)
class YearRange:
    """The span of years mentioned in a title."""

    start: int
    end: int

    def __str__(self) -> str:
        return str(self.start) if self.start == self.end else f"{self.start}–{self.end}"

    def covers(self, year: int) -> bool:
        return self.start <= year <= self.end


def _expand_short_range(first_year: int, suffix: str) -> int | None:
    """Turn ("2022", "23") into 2023, and ("1999", "00") into 2000."""
    century = (first_year // 100) * 100
    candidate = century + int(suffix)
    if candidate < first_year:  # century rollover, e.g. 1999-00
        candidate += 100
    if candidate - first_year > 1:  # "2008-19" is not fiscal shorthand
        return None
    return candidate


def extract_years(title: str) -> YearRange | None:
    """Find the period a title refers to, or None when it names no year.

    Returns the full span, so "from 2014 to 2023" reports 2014-2023 rather than
    picking one end. A title naming a single year reports it as both ends.
    """
    if not title:
        return None

    years: set[int] = set()

    for match in _SHORT_RANGE.finditer(title):
        first = int(match.group(1))
        expanded = _expand_short_range(first, match.group(2))
        years.add(first)
        if expanded is not None:
            years.add(expanded)

    for match in _FULL_YEAR.finditer(title):
        years.add(int(match.group(0)))

    years = {y for y in years if _MIN_YEAR <= y <= _MAX_YEAR}
    if not years:
        return None
    return YearRange(start=min(years), end=max(years))
