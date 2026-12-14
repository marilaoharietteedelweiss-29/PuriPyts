"""Tests for IQROutlierDetector and ZScoreOutlierDetector."""

import math

import pandas as pd
import pytest

from puripyts import IQROutlierDetector, OutlierDetector, ZScoreOutlierDetector
from puripyts.outliers import _mean, _percentile, _std


def test_percentile_helper_matches_known_values():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # median of 1..10 should be 5.5
    assert _percentile(values, 0.5) == 5.5


def test_percentile_single_value():
    assert _percentile([42], 0.9) == 42


def test_percentile_rejects_empty_list():
    with pytest.raises(ValueError):
        _percentile([], 0.5)


def test_mean_and_std_helpers():
    values = [2, 4, 4, 4, 5, 5, 7, 9]  # classic stats-textbook example, std should be 2
    assert _mean(values) == 5
    assert math.isclose(_std(values), 2.0, rel_tol=1e-9)


def test_cant_instantiate_outlier_detector_directly():
    with pytest.raises(TypeError):
        OutlierDetector()


def test_iqr_detects_the_obvious_outlier(numbers_df):
    detector = IQROutlierDetector()
    mask = detector.detect(numbers_df)
    assert mask["x"].iloc[-1] == True  # noqa: E712 - the 100 in the fixture
    assert mask["x"].iloc[:-1].sum() == 0


def test_iqr_remove_action(numbers_df):
    out = IQROutlierDetector(action="remove").clean(numbers_df)
    assert len(out) == 9
    assert 100 not in out["x"].values


def test_iqr_cap_action(numbers_df):
    out = IQROutlierDetector(action="cap").clean(numbers_df)
    assert len(out) == 10  # cap keeps every row
    assert out["x"].max() < 100


def test_zscore_detects_the_obvious_outlier(numbers_df):
    detector = ZScoreOutlierDetector(threshold=2.0)
    mask = detector.detect(numbers_df)
    assert mask["x"].iloc[-1] == True  # noqa: E712


def test_zscore_all_same_value_has_no_outliers():
    df = pd.DataFrame({"x": [5, 5, 5, 5]})
    mask = ZScoreOutlierDetector().detect(df)
    assert not mask["x"].any()


def test_invalid_action_rejected():
    with pytest.raises(ValueError):
        IQROutlierDetector(action="explode")


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        IQROutlierDetector(threshold=-1)
    with pytest.raises(ValueError):
        ZScoreOutlierDetector(threshold=0)


def test_non_numeric_column_rejected():
    df = pd.DataFrame({"name": ["a", "b", "c"]})
    with pytest.raises(TypeError):
        IQROutlierDetector(columns=["name"]).detect(df)


def test_missing_column_rejected(numbers_df):
    with pytest.raises(KeyError):
        IQROutlierDetector(columns=["nope"]).detect(numbers_df)


def test_original_df_not_modified(numbers_df):
    snapshot = numbers_df.copy()
    IQROutlierDetector(action="cap").clean(numbers_df)
    pd.testing.assert_frame_equal(numbers_df, snapshot)


def test_repr_and_eq():
    a = IQROutlierDetector(threshold=1.5)
    b = IQROutlierDetector(threshold=1.5)
    assert a == b
    assert a != ZScoreOutlierDetector()
    assert "IQROutlierDetector" in repr(a)
