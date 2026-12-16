"""Tests for DateAmbiguityScanner."""

import pytest

from puripyts import DateAmbiguityScanner


def test_unambiguous_iso_date_not_flagged(dates_df):
    scanner = DateAmbiguityScanner("signup")
    out = scanner.clean(dates_df)
    assert out["signup_ambiguous"].iloc[0] == False  # noqa: E712 - "2024-01-15"


def test_unambiguous_because_day_over_twelve(dates_df):
    scanner = DateAmbiguityScanner("signup")
    out = scanner.clean(dates_df)
    assert out["signup_ambiguous"].iloc[1] == False  # noqa: E712 - "13/02/2024", 13 can't be a month


def test_genuinely_ambiguous_date_is_flagged(dates_df):
    scanner = DateAmbiguityScanner("signup")
    out = scanner.clean(dates_df)
    assert out["signup_ambiguous"].iloc[2] == True  # noqa: E712 - "03/04/2024"


def test_unparseable_value_not_flagged_as_ambiguous(dates_df):
    scanner = DateAmbiguityScanner("signup")
    out = scanner.clean(dates_df)
    assert out["signup_ambiguous"].iloc[4] == False  # noqa: E712 - "not a date"


def test_no_resolved_column_without_assume(dates_df):
    out = DateAmbiguityScanner("signup").clean(dates_df)
    assert "signup_iso" not in out.columns


def test_resolved_column_with_day_first_assumption(dates_df):
    out = DateAmbiguityScanner("signup", assume="day_first").clean(dates_df)
    # "03/04/2024" assumed day-first -> day=3, month=4
    assert out["signup_iso"].iloc[2] == "2024-04-03"


def test_resolved_column_with_month_first_assumption(dates_df):
    out = DateAmbiguityScanner("signup", assume="month_first").clean(dates_df)
    # "03/04/2024" assumed month-first -> month=3, day=4
    assert out["signup_iso"].iloc[2] == "2024-03-04"


def test_unambiguous_values_resolved_the_same_regardless_of_assumption(dates_df):
    day_first = DateAmbiguityScanner("signup", assume="day_first").clean(dates_df)
    month_first = DateAmbiguityScanner("signup", assume="month_first").clean(dates_df)
    assert day_first["signup_iso"].iloc[0] == month_first["signup_iso"].iloc[0] == "2024-01-15"


def test_invalid_assume_rejected():
    with pytest.raises(ValueError):
        DateAmbiguityScanner("signup", assume="whenever")


def test_missing_column_raises(dates_df):
    with pytest.raises(KeyError):
        DateAmbiguityScanner("nope").clean(dates_df)


def test_invalid_calendar_dates():
    """Ensure invalid dates are not resolved into ISO format."""
    import pandas as pd

    df = pd.DataFrame({
        "date": [
            "2024-02-30",
            "2024-13-01",
            "31/04/2024",
            "2024-02-29",
            "03/04/2024"
        ]
    })

    scanner = DateAmbiguityScanner("date", assume="day_first")
    result = scanner.clean(df)

    assert result["date_iso"].tolist() == [
        None, None, None, "2024-02-29", "2024-04-03"
    ]

    assert result["date_ambiguous"].tolist() == [
        False, False, False, False, True
    ]
