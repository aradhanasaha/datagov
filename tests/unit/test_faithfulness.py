"""Tests for number formatting and the faithfulness check."""

import pytest

from app.llm.faithfulness import (
    allowed_numbers,
    extract_numbers,
    format_number,
    is_faithful,
    unsupported_numbers,
)

# --- formatting ------------------------------------------------------------


def test_whole_numbers_lose_the_decimals() -> None:
    """ "600 markets", not "600.00 markets"."""
    assert format_number(600) == "600"
    assert format_number(600.0) == "600"


def test_large_numbers_get_thousands_separators() -> None:
    assert format_number(3274520.782608696) == "3,274,520.78"


def test_rounding_is_to_two_decimals() -> None:
    assert format_number(2.346) == "2.35"
    assert format_number(2.344) == "2.34"


def test_rounding_is_bankers_rounding() -> None:
    """Python rounds half to even, so 1.005 becomes 1.00 rather than 1.01.
    Documented rather than worked around: the exact value travels alongside
    the rounded one, so nothing is lost."""
    assert format_number(1.005) == "1.00"
    assert format_number(2.675) == "2.67"


def test_values_too_small_for_two_decimals_keep_precision() -> None:
    """ "0.00" would report a real quantity as nothing."""
    assert format_number(0.00042) == "0.00042"
    assert format_number(0.0) == "0"


def test_negative_numbers_are_formatted() -> None:
    assert format_number(-1234.567) == "-1,234.57"


# --- extraction ------------------------------------------------------------


def test_numbers_are_extracted_from_prose() -> None:
    found = extract_numbers("The mean was 3,274,520.78 across 23 of 29 states in 2024.")
    assert 3274520.78 in found
    assert 23 in found and 29 in found and 2024 in found


def test_text_without_numbers_yields_none() -> None:
    assert extract_numbers("No matching data was found.") == []


def test_negatives_and_decimals_are_caught() -> None:
    assert extract_numbers("fell by -3.2 points") == [-3.2]


# --- what an answer may contain --------------------------------------------


def _result_table() -> list[dict[str, object]]:
    return [
        {"state": "Punjab", "mean": 4182.5, "rows_used": 3, "rows_excluded": 1},
        {"state": "Kerala", "mean": 900.0, "rows_used": 8, "rows_excluded": 0},
    ]


def test_values_from_the_table_are_allowed() -> None:
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    assert is_faithful("Punjab averaged 4,182.5 and Kerala 900.", allowed)


def test_coverage_counts_are_allowed() -> None:
    """ "23 of 29 states" must be sayable."""
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    assert is_faithful("Across the 23 of 29 states that reported...", allowed)


def test_numbers_from_the_question_are_allowed() -> None:
    """A year the user asked about is not a hallucination."""
    allowed = allowed_numbers([], ["rainfall in West Bengal in 2015"], [0, 0, 0])
    assert is_faithful("In 2015 the figure was not available.", allowed)


def test_numbers_inside_group_keys_are_allowed() -> None:
    table = [{"year": "2019", "sum": 10.0}]
    allowed = allowed_numbers(table, [], [1, 1, 0])
    assert is_faithful("In 2019 the total was 10.", allowed)


# --- catching invention ----------------------------------------------------


def test_an_invented_number_is_caught() -> None:
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    violations = unsupported_numbers("Punjab averaged 5,000.", allowed)
    assert violations == [5000.0]


def test_an_approximation_is_caught() -> None:
    """The model must copy 3,274,520.78, not write "about 3.3 million"."""
    allowed = allowed_numbers([{"mean": 3274520.78}], [], [29, 23, 6])
    assert unsupported_numbers("The mean is about 3.3 million.", allowed) == [3.3]


def test_a_computed_total_is_caught() -> None:
    """The model may not add the groups together itself."""
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    assert unsupported_numbers("Together they total 5,082.5.", allowed) == [5082.5]


def test_a_percentage_the_result_does_not_contain_is_caught() -> None:
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    assert unsupported_numbers("That is 78% of the national figure.", allowed) == [78.0]


def test_every_violation_is_reported_not_just_the_first() -> None:
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    assert unsupported_numbers("Values of 11 and 12 were seen.", allowed) == [11.0, 12.0]


# --- tolerance -------------------------------------------------------------


def test_float_representation_error_is_absorbed() -> None:
    """0.1 + 0.2 != 0.3 must not count as a fabrication."""
    allowed = allowed_numbers([{"v": 0.30000000000000004}], [], [1, 1, 0])
    assert is_faithful("The value is 0.3.", allowed)


def test_tolerance_is_not_a_licence_to_approximate() -> None:
    allowed = allowed_numbers([{"v": 100.0}], [], [1, 1, 0])
    assert unsupported_numbers("The value is 101.", allowed) == [101.0]


@pytest.mark.parametrize("claimed", ["4,182.5", "4182.5"])
def test_separators_do_not_affect_matching(claimed: str) -> None:
    allowed = allowed_numbers(_result_table(), [], [29, 23, 6])
    assert is_faithful(f"Punjab averaged {claimed}.", allowed)
