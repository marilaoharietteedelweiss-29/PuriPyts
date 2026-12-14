"""Tests for MissingValueImputer."""

import pandas as pd
import pytest

from puripyts import MissingValueImputer
from puripyts.missing import _manual_mean, _manual_median, _manual_mode


def test_manual_mean():
    assert _manual_mean([1, 2, 3, 4]) == 2.5


def test_manual_median_odd_count():
    assert _manual_median([5, 1, 3]) == 3


def test_manual_median_even_count():
    assert _manual_median([1, 2, 3, 4]) == 2.5


def test_manual_mode_picks_most_frequent():
    assert _manual_mode([1, 2, 2, 3]) == 2


def test_manual_mode_tie_goes_to_first_seen():
    assert _manual_mode([3, 1, 3, 1]) == 3


def test_mean_strategy_fills_numeric_column():
    df = pd.DataFrame({"age": [10.0, 20.0, None]})
    out = MissingValueImputer(strategy="mean").clean(df)
    assert out["age"].iloc[2] == 15.0


def test_median_strategy():
    df = pd.DataFrame({"age": [1.0, 2.0, 3.0, None]})
    out = MissingValueImputer(strategy="median").clean(df)
    assert out["age"].iloc[3] == 2.0


def test_mode_strategy_works_on_text():
    df = pd.DataFrame({"city": ["cebu", "cebu", "manila", None]})
    out = MissingValueImputer(strategy="mode").clean(df)
    assert out["city"].iloc[3] == "cebu"


def test_constant_strategy():
    df = pd.DataFrame({"age": [1.0, None]})
    out = MissingValueImputer(strategy="constant", fill_value=0).clean(df)
    assert out["age"].iloc[1] == 0


def test_constant_requires_fill_value():
    with pytest.raises(ValueError):
        MissingValueImputer(strategy="constant")


def test_drop_strategy_removes_rows_with_missing_values():
    df = pd.DataFrame({"age": [1.0, None, 3.0]})
    out = MissingValueImputer(strategy="drop").clean(df)
    assert len(out) == 2


def test_mean_skips_non_numeric_columns():
    df = pd.DataFrame({"city": ["cebu", None]})
    out = MissingValueImputer(strategy="mean").clean(df)
    assert pd.isna(out["city"].iloc[1])  # can't average text, left as-is


def test_invalid_strategy_rejected():
    with pytest.raises(ValueError):
        MissingValueImputer(strategy="guess")


def test_count_missing(messy_df):
    counts = MissingValueImputer().count_missing(messy_df)
    assert counts["age"] == 2


def test_original_df_not_modified():
    df = pd.DataFrame({"age": [1.0, None, 3.0]})
    snapshot = df.copy()
    MissingValueImputer(strategy="mean").clean(df)
    pd.testing.assert_frame_equal(df, snapshot)
