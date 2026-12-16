"""How much to trust a search result.

WHAT WAS MEASURED, AND WHY THE VERDICT IS COARSE
------------------------------------------------
The intent was a confidence score built from the signals retrieval already
produces: relaxation level, how many terms survived, total matches, and how
many terms the top candidate contains. Run against both eval sets (40
questions, 9 retrieval misses), no threshold on those signals separates a hit
from a miss:

    rule                               fires  caught  wasted  precision
    dropped >= 1                          30       3      27  10%
    dropped >= 2 and matches <= 5         11       3       8  27%
    dropped >= 3 and matches <= 2          4       2       2  50%
    level >= 3                             6       2       4  33%
    top < n                               15       2      13  13%

And the pair that settles it:

    A12  hit=True   n=6 dropped=4 level=4 matches=1 top=6
    A15  hit=False  n=6 dropped=4 level=4 matches=1 top=6

Identical on every signal, opposite outcomes. This is not a tuning problem.
Every signal above is derived from document frequency, and df-based
informativeness is the thing that is broken: `want` appears in 274 of 162,243
datasets and `electricity` in 5,750, so relaxation keeps `want` and drops
`electricity` AND THEN REPORTS that it kept the informative word. A detector
built from df would be built from the same broken measure as the bug.

The shipped rule below (dropped >= 3 and matches <= 2) fires four times across
both sets: twice on a real miss (A10, A15) and twice on a search that had
already found the right dataset (A12, A13). 50%. That would be tolerable if
the downside were a wasted call, but the orchestrator keeps whichever result
scores better, so a broader rewrite can replace the correct answer.

So WEAK exists and is computed, but it is not trusted by default. Six of the
nine misses are ranking failures anyway - the right dataset was retrieved and
shown at rank 11 to 40 - and no query rewrite reaches those without guessing
the target's title, which is the model selecting a dataset rather than
proposing vocabulary.

The signal that WOULD discriminate is co-occurrence support: AND(want, delhi)
matches 0 datasets while AND(pollut, delhi) matches 32. That is deterministic,
it is not df, and it fixes the relaxation ordering as well as the detection.
Until it exists, EMPTY is the only verdict worth acting on.
"""

from dataclasses import dataclass, field
from typing import Literal

from app.search.types import SearchResult

Verdict = Literal["confident", "weak", "empty"]

# A WEAK verdict needs BOTH: terms were given up, and what survived matched
# almost nothing. Either alone describes successful searches - 30 of 40
# questions dropped at least one term and 31 of those 40 found their dataset.
WEAK_MIN_DROPPED = 3
WEAK_MAX_MATCHES = 2


@dataclass(frozen=True)
class Assessment:
    """A verdict plus the reasons for it, in words a UI can print.

    The reasons are not debug output. The project's rule is that a person can
    see what their answer was computed from, and "we gave up on three of your
    words and found one dataset" is part of that.
    """

    verdict: Verdict
    reasons: list[str] = field(default_factory=list)

    @property
    def is_confident(self) -> bool:
        return self.verdict == "confident"

    @property
    def should_retry(self) -> bool:
        """Whether a query rewrite is worth one LLM call."""
        return self.verdict in ("empty", "weak")


def assess(result: SearchResult, terms_asked: int) -> Assessment:
    """Judge a search result on retrieval's own signals.

    `terms_asked` is how many topic terms went in, which the result does not
    carry: terms_used plus terms_dropped is the count AFTER resolution against
    the index, and a word the catalog has never seen is in neither list.
    """
    reasons: list[str] = []

    if not result.candidates:
        return Assessment("empty", ["nothing in the catalog matched these words"])

    if result.below_floor:
        return Assessment(
            "empty",
            [
                f"only {len(result.terms_used)} word"
                f"{'' if len(result.terms_used) == 1 else 's'} could be matched, "
                "below the coverage floor"
            ],
        )

    dropped = len(result.terms_dropped)
    if dropped >= WEAK_MIN_DROPPED and result.total_matches <= WEAK_MAX_MATCHES:
        reasons.append(
            f"{dropped} of {terms_asked or dropped} words were given up to find "
            f"anything, and only {result.total_matches} dataset"
            f"{'' if result.total_matches == 1 else 's'} matched what was left"
        )
        return Assessment("weak", reasons)

    return Assessment("confident", reasons)
