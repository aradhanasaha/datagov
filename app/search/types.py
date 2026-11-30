"""Value types for dataset discovery.

`search()` deliberately takes STRUCTURED input, not a sentence. Splitting a
question into topic terms ("rainfall") and filter values ("West Bengal", 2010)
is a language problem and belongs to the caller. Keeping it out of here means
the whole retrieval path is deterministic and testable with no model involved.
"""

from dataclasses import dataclass, field
from typing import Any

from app.search.years import YearRange


@dataclass(frozen=True)
class SearchRequest:
    """What to look for.

    topic_terms:  what the dataset is ABOUT. Filter values must already be
                  removed by the caller; a state name left in here will be
                  ANDed against catalog metadata that does not contain it.
    prefer_state: a ranking preference, never a filter. A dataset whose
                  metadata mentions this state is boosted, but national
                  datasets still compete and can still win.
    """

    topic_terms: list[str]
    prefer_state: str | None = None
    limit: int = 5


@dataclass(frozen=True)
class Candidate:
    """One dataset, with its score broken out rather than pre-summed.

    The three components are kept separate so a surprising ranking can be
    explained instead of guessed at.
    """

    resource_id: str
    title: str
    org: list[str]
    sector: list[str]
    fields: list[dict[str, Any]]
    doc_len: int
    confirm_count: int
    matched_terms: list[str]
    bm25: float
    confirm_boost: float
    state_boost: float

    # The period the title refers to. DISPLAY ONLY - deliberately absent
    # from `score`, because a recency weight cannot be chosen honestly
    # without an eval set of questions with known-correct datasets.
    coverage: YearRange | None = None

    @property
    def score(self) -> float:
        return self.bm25 + self.confirm_boost + self.state_boost


@dataclass(frozen=True)
class SearchResult:
    """Candidates plus an honest account of how hard we had to try.

    relaxation_level 0 means every term matched. Anything higher means terms
    were dropped to find results at all, and the caller is expected to say so
    to the user: showing degraded results silently is worse than showing none.
    """

    candidates: list[Candidate] = field(default_factory=list)
    terms_used: list[str] = field(default_factory=list)
    terms_dropped: list[str] = field(default_factory=list)
    relaxation_level: int = 0
    total_matches: int = 0

    # True when nothing matched at or above the coverage floor, and these
    # results came from relaxing below it. They are "closest matches" for
    # FR11's suggestion list, NOT candidates an answer may be built on.
    below_floor: bool = False

    @property
    def is_exact(self) -> bool:
        return self.relaxation_level == 0

    @property
    def is_answerable(self) -> bool:
        """Candidates worth planning against."""
        return bool(self.candidates) and not self.below_floor

    @property
    def is_empty(self) -> bool:
        """True only when the catalog contains none of the terms at all.

        Relaxation cannot rescue a word that appears in no dataset; at that
        point the caller should fall through to a live data.gov.in lookup or
        say plainly that nothing fits.
        """
        return not self.candidates
