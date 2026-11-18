"""Tests for phrase normalisation and client hashing."""

from app.search.confirm import hash_client, normalise_phrase


def test_word_order_collapses_to_one_key() -> None:
    """Tokens are sorted, so these are the same phrase, not two unrelated ones."""
    assert normalise_phrase("rainfall in West Bengal") == normalise_phrase("West Bengal rainfall")


def test_filler_words_are_dropped() -> None:
    assert normalise_phrase("show me the rainfall data") == "rainfall"


def test_case_and_punctuation_are_ignored() -> None:
    assert normalise_phrase("Rainfall, West-Bengal!") == normalise_phrase("rainfall west bengal")


def test_digits_are_kept() -> None:
    assert "2010" in normalise_phrase("rainfall 2010")


def test_an_all_filler_phrase_keeps_its_words_rather_than_vanishing() -> None:
    """An empty key would collide with every other empty key."""
    assert normalise_phrase("show me the data") != ""


def test_empty_input_gives_an_empty_key() -> None:
    assert normalise_phrase("") == ""
    assert normalise_phrase("!!!") == ""


def test_synonyms_still_produce_different_keys() -> None:
    """A known, accepted limit: sorting fixes word order, not meaning."""
    assert normalise_phrase("groundwater punjab") != normalise_phrase("water table punjab")


def test_client_identifier_is_hashed_not_stored() -> None:
    hashed = hash_client("203.0.113.9")
    assert hashed is not None
    assert "203.0.113.9" not in hashed
    assert len(hashed) == 32


def test_hashing_is_stable_and_distinguishes_clients() -> None:
    assert hash_client("a") == hash_client("a")
    assert hash_client("a") != hash_client("b")


def test_no_client_means_no_hash() -> None:
    assert hash_client(None) is None
    assert hash_client("") is None
