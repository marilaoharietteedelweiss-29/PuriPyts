"""Tests for MissingValueHandler."""

import numpy as np
import pandas as pd
import pytest

from puripyts import BaseCleaner, MissingValueHandler


@pytest.fixture
def df():
    return pd.DataFrame({
        "age":  [10.0, np.nan, 30.0, 30.0],
        "city": ["a", "b", None, "b"],
    })


def test_is_a_base_cleaner():
    assert isinstance(MissingValueHandler(), BaseCleaner)


def test_defaults():
    h = MissingValueHandler()
    assert h.strategy == "mean"
    assert h.fill_value is None


def test_invalid_strategy():
    with pytest.raises(ValueError):
        MissingValueHandler(strategy="average")


def test_constant_requires_fill_value():
    with pytest.raises(ValueError):
        MissingValueHandler(strategy="constant")


def test_constant_allows_zero_fill_value():
    out = MissingValueHandler(strategy="constant", fill_value=0).clean(
        pd.DataFrame({"a": [1, np.nan]}))
    assert out["a"].tolist() == [1.0, 0.0]


def test_mean(df):
    out = MissingValueHandler("mean").clean(df)
    assert out["age"].tolist() == [10.0, pytest.approx(70 / 3), 30.0, 30.0]


def test_median(df):
    out = MissingValueHandler("median").clean(df)
    assert out.loc[1, "age"] == 30.0


def test_mean_and_median_skip_text_columns(df):
    out = MissingValueHandler("mean").clean(df)
    assert out["city"].isna().sum() == 1  # text column untouched


def test_mode_fills_numeric_and_text(df):
    out = MissingValueHandler("mode").clean(df)
    assert out.loc[1, "age"] == 30.0
    assert out.loc[2, "city"] == "b"
    assert out.isna().sum().sum() == 0


def test_mode_on_all_empty_column_is_skipped():
    out = MissingValueHandler("mode").clean(pd.DataFrame({"a": [np.nan, np.nan]}))
    assert out["a"].isna().all()


def test_constant_fill(df):
    out = MissingValueHandler("constant", fill_value="N/A").clean(df[["city"]])
    assert out.loc[2, "city"] == "N/A"


def test_drop(df):
    out = MissingValueHandler("drop").clean(df)
    assert len(out) == 2
    assert out.isna().sum().sum() == 0


def test_columns_limits_scope(df):
    out = MissingValueHandler("constant", fill_value="x", columns=["city"]).clean(df)
    assert out["age"].isna().sum() == 1  # untouched
    assert out["city"].isna().sum() == 0


def test_drop_with_columns_only_checks_those(df):
    out = MissingValueHandler("drop", columns=["age"]).clean(df)
    assert len(out) == 3  # the row with missing city is kept


def test_unknown_column_raises(df):
    with pytest.raises(KeyError):
        MissingValueHandler(columns=["nope"]).clean(df)


def test_original_not_modified(df):
    snapshot = df.copy()
    MissingValueHandler("mean").clean(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_count_missing(df):
    counts = MissingValueHandler().count_missing(df)
    assert counts["age"] == 1 and counts["city"] == 1


def test_count_missing_respects_columns(df):
    counts = MissingValueHandler(columns=["age"]).count_missing(df)
    assert list(counts.index) == ["age"]


def test_log_and_rows_affected(df):
    h = MissingValueHandler("mode")
    h.clean(df)
    assert h.rows_affected == 2
    assert "Filled 2" in h.log[-1]


def test_drop_log(df):
    h = MissingValueHandler("drop")
    h.clean(df)
    assert h.rows_affected == 2
    assert "Dropped 2" in h.log[-1]


def test_no_missing_values_changes_nothing():
    clean = pd.DataFrame({"a": [1, 2]})
    h = MissingValueHandler()
    pd.testing.assert_frame_equal(h.clean(clean), clean)
    assert h.rows_affected == 0


def test_non_dataframe_rejected():
    with pytest.raises(TypeError):
        MissingValueHandler().clean([1, 2])


def test_repr_and_eq():
    assert repr(MissingValueHandler("median")) == \
        "MissingValueHandler(strategy='median', fill_value=None, columns=None)"
    assert MissingValueHandler("median") == MissingValueHandler("median")
    assert MissingValueHandler("median") != MissingValueHandler("mean")
