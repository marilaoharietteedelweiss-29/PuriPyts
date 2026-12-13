"""Tests for OutlierHandler."""

import numpy as np
import pandas as pd
import pytest

from puripyts import BaseCleaner, OutlierHandler


def test_is_a_base_cleaner():
    assert isinstance(OutlierHandler(), BaseCleaner)


def test_defaults():
    h = OutlierHandler()
    assert (h.method, h.threshold, h.action) == ("iqr", 1.5, "remove")


def test_zscore_default_threshold():
    assert OutlierHandler(method="zscore").threshold == 3.0


def test_custom_threshold():
    assert OutlierHandler(threshold=2).threshold == 2.0


@pytest.mark.parametrize("kwargs", [
    {"method": "mad"},
    {"action": "delete"},
    {"threshold": 0},
    {"threshold": -1},
])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        OutlierHandler(**kwargs)


def test_iqr_bounds():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
    lower, upper = OutlierHandler().get_bounds(s)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    assert lower == pytest.approx(q1 - 1.5 * (q3 - q1))
    assert upper == pytest.approx(q3 + 1.5 * (q3 - q1))


def test_zscore_bounds():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    lower, upper = OutlierHandler(method="zscore", threshold=2).get_bounds(s)
    assert lower == pytest.approx(s.mean() - 2 * s.std())
    assert upper == pytest.approx(s.mean() + 2 * s.std())


def test_zscore_bounds_constant_column():
    lower, upper = OutlierHandler(method="zscore").get_bounds(pd.Series([5, 5, 5]))
    assert lower == upper == 5


def test_detect_flags_only_the_outlier(numbers_df):
    mask = OutlierHandler().detect(numbers_df)
    assert mask["x"].tolist() == [False] * 9 + [True]
    assert not mask["y"].any()


def test_detect_does_not_change_data(numbers_df):
    snapshot = numbers_df.copy()
    OutlierHandler().detect(numbers_df)
    pd.testing.assert_frame_equal(numbers_df, snapshot)


def test_detect_constant_column_has_no_outliers():
    mask = OutlierHandler().detect(pd.DataFrame({"a": [3, 3, 3, 3]}))
    assert not mask.values.any()


def test_remove(numbers_df):
    h = OutlierHandler(action="remove")
    out = h.clean(numbers_df)
    assert len(out) == 9
    assert out["x"].max() == 18
    assert h.rows_affected == 1
    assert "Removed 1 row(s)" in h.log[-1]


def test_cap(numbers_df):
    h = OutlierHandler(action="cap")
    out = h.clean(numbers_df)
    lower, upper = h.get_bounds(numbers_df["x"])
    assert len(out) == 10
    assert out["x"].max() == pytest.approx(upper)
    assert out["x"].min() >= lower
    assert h.rows_affected == 1
    assert "Capped 1" in h.log[-1]


def test_cap_leaves_normal_values_alone(numbers_df):
    out = OutlierHandler(action="cap").clean(numbers_df)
    assert out["x"].iloc[:9].tolist() == numbers_df["x"].iloc[:9].tolist()


def test_zscore_method_removes_extreme_value():
    values = [10.0] * 20 + [1000.0]
    out = OutlierHandler(method="zscore", threshold=3).clean(pd.DataFrame({"v": values}))
    assert len(out) == 20


def test_columns_limit_scope(numbers_df):
    out = OutlierHandler(columns=["y"]).clean(numbers_df)
    assert len(out) == 10  # outlier in x is ignored


def test_ignores_text_columns_by_default(numbers_df):
    df = numbers_df.assign(label=list("abcdefghij"))
    out = OutlierHandler().clean(df)
    assert "label" in out.columns and len(out) == 9


def test_unknown_column_raises(numbers_df):
    with pytest.raises(KeyError):
        OutlierHandler(columns=["nope"]).clean(numbers_df)


def test_non_numeric_column_raises(numbers_df):
    df = numbers_df.assign(label=list("abcdefghij"))
    with pytest.raises(TypeError):
        OutlierHandler(columns=["label"]).clean(df)


def test_missing_values_are_ignored():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 800.0]})
    out = OutlierHandler().clean(df)
    assert 800.0 not in out["a"].values
    assert out["a"].isna().sum() == 1  # the NaN row is kept


def test_original_not_modified(numbers_df):
    snapshot = numbers_df.copy()
    OutlierHandler(action="cap").clean(numbers_df)
    OutlierHandler(action="remove").clean(numbers_df)
    pd.testing.assert_frame_equal(numbers_df, snapshot)


def test_non_dataframe_rejected():
    with pytest.raises(TypeError):
        OutlierHandler().clean([1, 2, 3])


def test_repr_and_eq():
    assert repr(OutlierHandler(action="cap")) == \
        "OutlierHandler(method='iqr', threshold=1.5, action='cap', columns=None)"
    assert OutlierHandler() == OutlierHandler()
    assert OutlierHandler() != OutlierHandler(action="cap")
