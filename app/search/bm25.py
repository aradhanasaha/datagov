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


# --- Co-occurrence support -------------------------------------------------
# How many datasets a term must share with some OTHER term of the same query
# before it counts as part of that query's topic.
#
# Two, for the same reason MIN_TERMS_MATCHED is two: one dataset holding both
# words can be a coincidence of vocabulary, two rarely is.
#
# This threshold is not a free parameter - it is pinned from both sides by
# measurement over the 40-question eval set plus the live failures:
#
#   support 0   want, know          filler, must be dropped
#   support 1   specific            filler, must be dropped
#   support 2   kerala              TOPIC, must be kept   <- the binding case
#   support 3   modal               TOPIC, must be kept
#   support 5   npca                TOPIC, must be kept
#
# Raising it to 3 would discard `kerala` from "how many people died of covid
# in kerala". Lowering it to 1 would keep `specific`. Two is the only value
# that separates the two groups, and `kerala` is the margin: one dataset
# either way and this rule would need rethinking rather than retuning.
MIN_SUPPORT = 2


def relaxation_order(
    document_frequencies: Mapping[str, int],
    support: Mapping[str, int] | None = None,
) -> list[str]:
    """Terms most informative first. Relaxation drops from the END.

    Rare terms are informative, so they sort first: dropping "rainfall"
    (df 70) while keeping "annual" (df 2,679) would return thousands of
    datasets about anything annual, which is the opposite of helpful.

    A term with df 0 is the exception. It is not rare, it is ABSENT - no
    dataset contains it - so ANDing it in guarantees zero results no matter
    what else matches. Such terms sort LAST and are therefore dropped FIRST.
    Ordering them as "rarest" would keep the one word that cannot match while
    discarding every word that can.

    `support` fixes what document frequency alone gets WRONG. df measures how
    rare a word is in the catalog; it cannot measure whether the word has
    anything to do with the rest of the question. A rare word that belongs to
    no dataset the other words appear in is not informative, it is filler -
    and because it is rare, df ranks it as the single most informative term in
    the query and relaxation protects it to the last:

        "i want to know about delhi pollution data"
          know   df      6   co-occurs with nothing     <- kept by df
          want   df     19   co-occurs with nothing     <- kept by df
          pollut df    853   co-occurs with delhi (32)  <- dropped by df
          delhi  df  3,839   co-occurs with pollut (32) <- dropped by df

    Relaxation duly gave up both topic words and searched for `want & know`,
    and a catalog of 162,243 datasets returned nothing a person asked for.
    Support is the signal that tells those two groups apart, and it is the one
    signal in the system NOT derived from df.

    So a term below MIN_SUPPORT is treated much as df 0 is: sorted after every
    supported term and therefore given up first. It is still TRIED at level 0,
    because being disconnected from the other words is evidence, not proof.

    A term is never asked for more support than it could possibly have. A word
    appearing in exactly ONE dataset cannot co-occur with anything twice, so
    judging it against MIN_SUPPORT would condemn every near-unique word in the
    catalog - and a word in one dataset is the most informative word there is,
    because matching it pins the answer exactly. The threshold is therefore
    `min(MIN_SUPPORT, df)`: such a word needs only to share its single dataset
    with another query term. Found by the test fixture, where `ambient`
    appears once and was being discarded as filler.

    SUPPORT NEEDS A DENSE CORPUS. Whether two words co-occur is a fact about
    how much text there is: across 162,243 datasets `community` and `centres`
    share hundreds, across the 140-record test fixture they share none, and
    the rule demotes them there. This is survivable only because support
    decides an ORDER, not a filter - a demoted term is still required at
    level 0 and given up only when the search would return nothing anyway. The
    cost of being wrong is a worse ranking, never a missing dataset. Do not
    promote this signal to a filter without re-measuring that.

    KNOWN LIMITATION: support is pairwise, so two filler words that happen to
    co-occur with each other prop each other up and neither is flagged. This
    is not hypothetical - it is why "how many people died of covid in kerala"
    is still wrong: `died` and `people` support each other at 8 and 5, so both
    survive, and df then drops `covid` and `kerala` because they are commoner.
    A fixed-point pass would close it.

    Passing no `support` keeps the df-only ordering, so a caller that cannot
    afford the extra query degrades to the previous behaviour rather than
    failing.
    """
    unsupported = (
        {
            t: support.get(t, 0) < min(MIN_SUPPORT, document_frequencies[t])
            for t in document_frequencies
        }
        if support is not None
        else {}
    )
    return sorted(
        document_frequencies,
        key=lambda t: (
            # Absent beats disconnected: a df-0 term can never match anything,
            # while a disconnected one can still match on its own.
            document_frequencies[t] == 0,
            unsupported.get(t, False),
            document_frequencies[t],
            t,
        ),
    )
