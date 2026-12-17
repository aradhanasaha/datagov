"""Tests for the scoring maths. No database, no SQL.

The hand-computed values below use the worked example from the design
discussion: a catalog of 162,446 documents with avgdl 42.
"""

import math

import pytest

from app.search.bm25 import (
    CONFIRM_BOOST_WEIGHT,
    MIN_SUPPORT,
    STATE_BOOST,
    bm25_score,
    confirm_boost,
    idf,
    relaxation_order,
    state_boost,
    term_score,
)

N_DOCS = 162_446
AVGDL = 42.0


# --- idf -------------------------------------------------------------------


def test_idf_matches_hand_computed_value() -> None:
    # ln((162446 - 93 + 0.5) / (93 + 0.5) + 1) = ln(1737.40) = 7.4601
    assert idf(93, N_DOCS) == pytest.approx(7.4601, abs=1e-4)


def test_rare_terms_are_worth_far_more_than_common_ones() -> None:
    """The whole reason for BM25: matching 'groundwater' (6 datasets) must
    count for more than matching 'district' (81,237)."""
    rare = idf(6, N_DOCS)
    common = idf(81_237, N_DOCS)
    assert rare > common
    assert rare / common > 10


def test_idf_falls_monotonically_as_df_rises() -> None:
    scores = [idf(df, N_DOCS) for df in (1, 10, 100, 1_000, 10_000, 100_000)]
    assert scores == sorted(scores, reverse=True)


def test_idf_of_a_universal_term_is_near_zero() -> None:
    """A word in 99% of documents should barely move the ranking - this is
    what protects us from leftover boilerplate vocabulary."""
    assert idf(160_819, N_DOCS) < 0.75


def test_idf_handles_degenerate_inputs() -> None:
    assert idf(0, 0) == 0.0
    assert idf(-5, N_DOCS) == idf(0, N_DOCS)
    assert idf(N_DOCS * 2, N_DOCS) == idf(N_DOCS, N_DOCS)


# --- term_score ------------------------------------------------------------


def test_term_score_matches_hand_computed_value() -> None:
    # tf=1, df=93, doc_len=24, avgdl=42
    # length_norm = 1 - 0.75 + 0.75*(24/42) = 0.678571
    # saturation  = 2.2 / (1 + 1.2*0.678571) = 1.21259
    # score       = 7.4601 * 1.21259 = 9.0459
    assert term_score(1, 93, N_DOCS, 24, AVGDL) == pytest.approx(9.0459, abs=1e-3)


def test_absent_term_scores_zero() -> None:
    assert term_score(0, 93, N_DOCS, 24, AVGDL) == 0.0


def test_repeated_occurrences_help_but_saturate() -> None:
    """k1 caps how much repetition can buy; the 10th occurrence must be worth
    far less than the 2nd."""
    s1 = term_score(1, 93, N_DOCS, 24, AVGDL)
    s2 = term_score(2, 93, N_DOCS, 24, AVGDL)
    s10 = term_score(10, 93, N_DOCS, 24, AVGDL)
    assert s1 < s2 < s10
    assert (s10 - s2) < (s2 - s1) * 3


def test_longer_documents_are_penalised() -> None:
    """Otherwise a dataset with 400 columns would outrank a precise one purely
    by containing more words."""
    short = term_score(1, 93, N_DOCS, 20, AVGDL)
    long = term_score(1, 93, N_DOCS, 400, AVGDL)
    assert short > long


def test_zero_avgdl_does_not_divide_by_zero() -> None:
    assert term_score(1, 93, N_DOCS, 24, 0.0) > 0


# --- bm25_score ------------------------------------------------------------


def test_bm25_sums_its_terms() -> None:
    tfs = {"groundwater": 1, "punjab": 1}
    dfs = {"groundwater": 93, "punjab": 9_700}
    expected = term_score(1, 93, N_DOCS, 24, AVGDL) + term_score(1, 9_700, N_DOCS, 24, AVGDL)
    assert bm25_score(tfs, dfs, N_DOCS, 24, AVGDL) == pytest.approx(expected)


def test_matching_the_rare_term_beats_matching_more_common_ones() -> None:
    """Match count is not what ranks: one rare hit should beat two common ones."""
    dfs = {"groundwater": 6, "level": 18_400, "punjab": 9_700}
    rare_only = bm25_score({"groundwater": 1}, dfs, N_DOCS, 24, AVGDL)
    two_common = bm25_score({"level": 1, "punjab": 1}, dfs, N_DOCS, 24, AVGDL)
    assert rare_only > two_common


def test_unknown_term_is_treated_as_maximally_rare() -> None:
    """A term missing from term_df has df 0, which must not crash."""
    assert bm25_score({"unicorn": 1}, {}, N_DOCS, 24, AVGDL) > 0


def test_empty_input_scores_zero() -> None:
    assert bm25_score({}, {}, N_DOCS, 24, AVGDL) == 0.0


# --- boosts ----------------------------------------------------------------


def test_confirm_boost_matches_hand_computed_value() -> None:
    assert confirm_boost(14) == pytest.approx(CONFIRM_BOOST_WEIGHT * math.log(15), abs=1e-6)


def test_no_confirmations_means_no_boost() -> None:
    assert confirm_boost(0) == 0.0
    assert confirm_boost(-3) == 0.0


def test_confirm_boost_is_bounded_in_practice() -> None:
    """Logarithmic so popularity can nudge the ranking but never swamp
    relevance: even 1,000 confirmations is worth under +3.5."""
    assert confirm_boost(1_000) < 3.5
    assert confirm_boost(1_000_000) < 7.0


def test_confirm_boost_grows_with_confirmations() -> None:
    assert confirm_boost(1) < confirm_boost(10) < confirm_boost(100)


def test_state_boost_is_a_flat_preference() -> None:
    assert state_boost(True) == STATE_BOOST
    assert state_boost(False) == 0.0


def test_state_boost_cannot_outrank_a_clearly_better_match() -> None:
    """A preference, not a filter: a national dataset matching a rare term must
    still beat a state-specific dataset that only matched a common one."""
    dfs = {"rainfall": 70, "report": 40_000}
    national = bm25_score({"rainfall": 1}, dfs, N_DOCS, 30, AVGDL) + state_boost(False)
    state_specific = bm25_score({"report": 1}, dfs, N_DOCS, 30, AVGDL) + state_boost(True)
    assert national > state_specific


# --- relaxation order ------------------------------------------------------


def test_relaxation_order_puts_rarest_first() -> None:
    dfs = {"annual": 2_679, "rainfall": 70, "subdivision": 13}
    assert relaxation_order(dfs) == ["subdivision", "rainfall", "annual"]


def test_relaxation_drops_the_least_informative_term_first() -> None:
    """Terms are dropped from the END of this list. Dropping 'rainfall' while
    keeping 'annual' would return thousands of unrelated datasets."""
    order = relaxation_order({"annual": 2_679, "rainfall": 70, "subdivision": 13})
    assert order[-1] == "annual"
    assert order[: len(order) - 1] == ["subdivision", "rainfall"]


def test_relaxation_order_is_deterministic_on_ties() -> None:
    assert relaxation_order({"b": 5, "a": 5, "c": 5}) == ["a", "b", "c"]


def test_relaxation_order_of_nothing_is_empty() -> None:
    assert relaxation_order({}) == []


# --- absent terms ----------------------------------------------------------
#
# A term with df 0 is not "rare", it is ABSENT: no dataset contains it, so
# ANDing it in guarantees zero results. Treating it as the rarest term kept
# the one word that could never match and dropped the ones that could.


def test_absent_terms_sort_last_so_they_are_dropped_first() -> None:
    order = relaxation_order({"rainfall": 70, "zzzqqxnotaword": 0})
    assert order == ["rainfall", "zzzqqxnotaword"]


def test_an_absent_term_never_outranks_a_rare_present_one() -> None:
    order = relaxation_order({"groundwater": 6, "typo": 0, "annual": 2_679})
    assert order == ["groundwater", "annual", "typo"]


def test_several_absent_terms_are_ordered_deterministically() -> None:
    order = relaxation_order({"bbb": 0, "aaa": 0, "rainfall": 70})
    assert order == ["rainfall", "aaa", "bbb"]


def test_all_terms_absent_still_returns_them_all() -> None:
    assert relaxation_order({"b": 0, "a": 0}) == ["a", "b"]


# --- co-occurrence support -------------------------------------------------
#
# Document frequency says how RARE a word is. It cannot say whether the word
# has anything to do with the rest of the question, and that gap is what made
# "i want to know about delhi pollution data" search for `want & know`: both
# are rare, so df protected them to the last, and both co-occur with nothing.
#
# The dfs and support counts below are the measured ones from the live
# catalog of 162,243 datasets, not invented numbers.

DELHI_POLLUTION_DFS = {"know": 6, "want": 19, "pollut": 853, "delhi": 3_839}
DELHI_POLLUTION_SUPPORT = {"know": 0, "want": 0, "pollut": 32, "delhi": 32}


def test_df_alone_keeps_the_filler_and_drops_the_topic() -> None:
    """The bug, pinned. Relaxation drops from the END, so df-only ordering
    gives up `pollution` and `delhi` and searches for `want & know`."""
    order = relaxation_order(DELHI_POLLUTION_DFS)
    assert order[:2] == ["know", "want"]
    assert order[-2:] == ["pollut", "delhi"]


def test_support_drops_the_filler_and_keeps_the_topic() -> None:
    """The fix. The two words that co-occur with nothing go to the end, so
    relaxation gives them up first and keeps the two that belong together."""
    order = relaxation_order(DELHI_POLLUTION_DFS, DELHI_POLLUTION_SUPPORT)
    assert order[:2] == ["pollut", "delhi"]
    assert order[-2:] == ["know", "want"]


def test_an_unsupported_term_is_still_tried_before_it_is_dropped() -> None:
    """Being disconnected from the other words is evidence, not proof, so an
    unsupported term stays in the list - at level 0 it is still required."""
    order = relaxation_order(DELHI_POLLUTION_DFS, DELHI_POLLUTION_SUPPORT)
    assert set(order) == set(DELHI_POLLUTION_DFS)


def test_support_at_the_threshold_counts_as_supported() -> None:
    """`kerala` in "how many people died of covid in kerala" has support
    exactly 2. It is the term that pins MIN_SUPPORT: one lower and it would
    be discarded as filler."""
    assert MIN_SUPPORT == 2
    order = relaxation_order({"kerala": 3_917, "covid": 194}, {"kerala": 2, "covid": 8})
    assert order == ["covid", "kerala"]
    order = relaxation_order({"kerala": 3_917, "covid": 194}, {"kerala": 1, "covid": 8})
    assert order == ["covid", "kerala"]


def test_rarity_still_orders_the_supported_terms() -> None:
    """Support is a gate, not a ranking. Above the threshold every term is
    equal and df decides, because grading by support was measured wrong: on
    "so2 chhattisgarh 2013" the pollutant has less support than the state."""
    dfs = {"so2": 703, "chhattisgarh": 4_280}
    order = relaxation_order(dfs, {"so2": 27, "chhattisgarh": 105})
    assert order == ["so2", "chhattisgarh"]


def test_an_absent_term_is_dropped_before_a_merely_disconnected_one() -> None:
    """df 0 can never match anything; support 0 can still match alone."""
    dfs = {"bitcoin": 0, "want": 19, "rainfall": 70}
    order = relaxation_order(dfs, {"bitcoin": 0, "want": 0, "rainfall": 5})
    assert order == ["rainfall", "want", "bitcoin"]


def test_support_for_an_unlisted_term_is_treated_as_none() -> None:
    """A term missing from the support map has demonstrated no co-occurrence,
    so it is unsupported rather than silently exempt."""
    order = relaxation_order({"rare": 5, "topic": 900}, {"topic": 40})
    assert order == ["topic", "rare"]


def test_omitting_support_keeps_the_previous_ordering() -> None:
    """A caller that cannot afford the extra query degrades to df-only."""
    dfs = {"annual": 2_679, "rainfall": 70, "subdivision": 13}
    assert relaxation_order(dfs, None) == relaxation_order(dfs)


def test_unsupported_terms_are_ordered_deterministically_among_themselves() -> None:
    order = relaxation_order({"bbb": 5, "aaa": 5, "topic": 900}, {"topic": 9})
    assert order == ["topic", "aaa", "bbb"]


def test_every_term_unsupported_falls_back_to_rarity() -> None:
    """When nothing co-occurs the gate tells the terms apart no better than
    df does, and the order must not become arbitrary."""
    dfs = {"annual": 2_679, "rainfall": 70, "subdivision": 13}
    order = relaxation_order(dfs, dict.fromkeys(dfs, 0))
    assert order == ["subdivision", "rainfall", "annual"]


def test_a_term_in_one_dataset_is_judged_against_what_it_could_reach() -> None:
    """A word appearing in exactly one dataset cannot co-occur with anything
    twice. Judged against MIN_SUPPORT flatly it would always look like filler,
    and a word in one dataset is the most informative word there is - matching
    it pins the answer. So it needs only to share its single dataset."""
    dfs = {"ambient": 1, "quality": 900}
    assert relaxation_order(dfs, {"ambient": 1, "quality": 40}) == ["ambient", "quality"]


def test_a_term_in_one_dataset_sharing_nothing_is_still_filler() -> None:
    """The other half: support 0 on a df-1 term means its one dataset holds
    none of the other words, which is the evidence the rule is looking for."""
    dfs = {"oddity": 1, "quality": 900}
    assert relaxation_order(dfs, {"oddity": 0, "quality": 40}) == ["quality", "oddity"]
