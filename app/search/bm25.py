"""BM25 scoring and the ranking boosts.

Pure arithmetic: no database, no SQL, no I/O. Everything here is unit-tested
against hand-computed values.

Why BM25 at all: it weights a term by how RARE it is across the whole catalog,
so matching "groundwater" (6 datasets) counts for far more than matching
"district" (81,237). Plain match-counting cannot tell those apart.
"""

import math
from collections.abc import Mapping

# --- BM25 parameters -------------------------------------------------------
# Standard literature defaults. k1 controls how fast repeated occurrences stop
# helping; b controls how hard long documents are penalised.
K1 = 1.2
B = 0.75

# --- Ranking boosts --------------------------------------------------------
# WARNING: unlike k1 and b, these two are GUESSES. There is no principled way
# to choose them without measuring against questions whose correct dataset is
# known (the PRD's 50-question eval set). Treat them as placeholders to tune,
# not as derived values.
CONFIRM_BOOST_WEIGHT = 0.5
STATE_BOOST = 1.5


def idf(df: int, n_docs: int) -> float:
    """Inverse document frequency: how surprising it is to see this term.

    `df` MUST be the count across the entire catalog, not across the candidate
    set. A term appearing in 2 of 3 candidates looks common, while being rare
    in all 162k — scoring on the subset would inverts the ranking.
    """
    if n_docs <= 0:
        return 0.0
    df = max(0, min(df, n_docs))
    return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)


def term_score(tf: int, df: int, n_docs: int, doc_len: int, avgdl: float) -> float:
    """BM25 contribution of a single term to a single document."""
    if tf <= 0:
        return 0.0
    length_norm = 1.0 - B + B * (doc_len / avgdl if avgdl > 0 else 1.0)
    saturation = (tf * (K1 + 1.0)) / (tf + K1 * length_norm)
    return idf(df, n_docs) * saturation


def bm25_score(
    term_frequencies: Mapping[str, int],
    document_frequencies: Mapping[str, int],
    n_docs: int,
    doc_len: int,
    avgdl: float,
) -> float:
    """Sum the per-term contributions for one document."""
    return sum(
        term_score(tf, document_frequencies.get(term, 0), n_docs, doc_len, avgdl)
        for term, tf in term_frequencies.items()
        if tf > 0
    )


def confirm_boost(confirm_count: int) -> float:
    """Reward datasets people have actually chosen before.

    Logarithmic on purpose: it saturates, so popularity can nudge the ranking
    but never swamp relevance. Even 1,000 confirmations is worth under +3.5.
    """
    if confirm_count <= 0:
        return 0.0
    return CONFIRM_BOOST_WEIGHT * math.log1p(confirm_count)


def state_boost(mentions_state: bool) -> float:
    """Prefer a state-specific dataset when one exists.

    A PREFERENCE, not a filter. Only 23.4% of the catalog has a state column
    and state-specific coverage is thin and uneven (measured: 476 Bengal
    literacy datasets, but 0 Bengal rainfall), so a national dataset must stay
    able to win when nothing local exists.
    """
    return STATE_BOOST if mentions_state else 0.0


def relaxation_order(document_frequencies: Mapping[str, int]) -> list[str]:
    """Terms most informative first. Relaxation drops from the END.

    Rare terms are informative, so they sort first: dropping "rainfall"
    (df 70) while keeping "annual" (df 2,679) would return thousands of
    datasets about anything annual, which is the opposite of helpful.

    A term with df 0 is the exception. It is not rare, it is ABSENT - no
    dataset contains it - so ANDing it in guarantees zero results no matter
    what else matches. Such terms sort LAST and are therefore dropped FIRST.
    Ordering them as "rarest" would keep the one word that cannot match while
    discarding every word that can.
    """
    return sorted(
        document_frequencies,
        key=lambda t: (document_frequencies[t] == 0, document_frequencies[t], t),
    )
