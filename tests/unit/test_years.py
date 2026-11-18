"""Tests for title year extraction.

Every title below is a real shape taken from the synced catalog.
"""

import pytest

from app.search.years import YearRange, extract_years


# --- real title shapes from the catalog -----------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (
            "Population Attending Educational Institutions ... for Maldah District "
            "of West Bengal, 2001",
            YearRange(2001, 2001),
        ),
        (
            "District-wise Details of Annual Average Rainfall of Gujarat from 2014 to 2023",
            YearRange(2014, 2023),
        ),
        (
            "Meteorological Sub-division Wise Annual Rainfall From 2002 To 2011",
            YearRange(2002, 2011),
        ),
        (
            "Sub-divisional Monthly Rainfall 1901-2017",
            YearRange(1901, 2017),
        ),
        (
            "Year-wise Details of Budget Estimates under Control of Pollution "
            "from 2022-23 to 2025-26",
            YearRange(2022, 2026),
        ),
        (
            "Item-wise HMIS report at State level for January-2008-09",
            YearRange(2008, 2009),
        ),
        ("District-wise monthly average rainfall in Haryana during 2012", YearRange(2012, 2012)),
    ],
)
def test_real_catalog_titles(title: str, expected: YearRange) -> None:
    assert extract_years(title) == expected


# --- fiscal-year shorthand -------------------------------------------------


def test_fiscal_shorthand_expands_the_two_digit_suffix() -> None:
    """2022-23 means 2022 to 2023, not 2022 to 23."""
    assert extract_years("Receipts 2022-23") == YearRange(2022, 2023)


def test_fiscal_shorthand_across_a_century_boundary() -> None:
    assert extract_years("Budget 1999-00") == YearRange(1999, 2000)


def test_a_wide_hyphen_range_is_not_treated_as_fiscal_shorthand() -> None:
    """'2008-19' is a span, so the suffix must not be read as 2009."""
    result = extract_years("Something 2008-19")
    assert result == YearRange(2008, 2008)


def test_en_dash_is_handled_like_a_hyphen() -> None:
    assert extract_years("Outlay 2021–22") == YearRange(2021, 2022)


# --- absence and noise -----------------------------------------------------


def test_title_without_a_year_returns_none() -> None:
    assert extract_years("Current Daily Price of Various Commodities from Various Markets") is None


def test_empty_title_returns_none() -> None:
    assert extract_years("") is None


def test_numbers_that_are_not_years_are_ignored() -> None:
    """Only 19xx and 20xx qualify, so capacities and counts do not."""
    assert extract_years("Installed Capacity 5000 MW across 1200 stations") is None


def test_year_like_numbers_inside_longer_digits_are_ignored() -> None:
    assert extract_years("Resource 1234201512345 identifier") is None


def test_years_outside_the_plausible_range_are_dropped() -> None:
    assert extract_years("Record 1850 survey") is None


# --- formatting ------------------------------------------------------------


def test_single_year_renders_without_a_range() -> None:
    assert str(YearRange(2001, 2001)) == "2001"


def test_span_renders_with_an_en_dash() -> None:
    assert str(YearRange(2014, 2023)) == "2014–2023"


def test_many_years_collapse_to_the_full_span() -> None:
    """Column-style titles list several years; report the span, not each one."""
    got = extract_years("Rainfall 2019, 2020, 2021, 2022 by state")
    assert got == YearRange(2019, 2022)
