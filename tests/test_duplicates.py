"""Tests for NearDuplicateDetector."""

import pandas as pd
import pytest

from puripyts import NearDuplicateDetector


def test_exact_mode_matches_old_drop_duplicates_behavior():
    df = pd.DataFrame({"name": ["Ana", "Ben", "Ana"]})
    out = NearDuplicateDetector(threshold=1.0).clean(df)
    assert len(out) == 2


def test_exact_mode_does_not_catch_near_matches():
    df = pd.DataFrame({"name": ["Ana Cruz", "ana cruz "]})
    out = NearDuplicateDetector(threshold=1.0).clean(df)
    assert len(out) == 2  # not exact matches, so both survive


def test_fuzzy_mode_catches_case_and_whitespace_differences(messy_df):
    detector = NearDuplicateDetector(subset=["name"], threshold=0.85)
    out = detector.clean(messy_df)
    # "Ana Cruz" / "ana cruz " and "Ben Reyes" / "Ben  Reyes" should each collapse to one
    assert len(out) == len(messy_df) - 2


def test_keep_first_vs_keep_last():
    df = pd.DataFrame({"name": ["Ana", "ana", "ana"]})
    first = NearDuplicateDetector(threshold=0.9, keep="first").clean(df)
    last = NearDuplicateDetector(threshold=0.9, keep="last").clean(df)
    assert first.index.tolist() == [0]
    assert last.index.tolist() == [2]


def test_find_duplicates_returns_groups(messy_df):
    detector = NearDuplicateDetector(subset=["name"], threshold=0.85)
    groups = detector.find_duplicates(messy_df)
    assert any(len(g) == 2 for g in groups)


def test_find_duplicates_does_not_remove_anything(messy_df):
    detector = NearDuplicateDetector(subset=["name"], threshold=0.85)
    detector.find_duplicates(messy_df)
    assert len(messy_df) == 10  # unchanged


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        NearDuplicateDetector(threshold=0)
    with pytest.raises(ValueError):
        NearDuplicateDetector(threshold=1.5)


def test_invalid_keep_rejected():
    with pytest.raises(ValueError):
        NearDuplicateDetector(keep="whatever")


def test_uses_own_matcher_by_default():
    detector = NearDuplicateDetector()
    assert detector.matcher is not None


def test_custom_matcher_is_used():
    from puripyts import StringMatcher
    matcher = StringMatcher(case_sensitive=True)
    detector = NearDuplicateDetector(threshold=0.9, matcher=matcher)
    assert detector.matcher is matcher


def test_repr_and_eq():
    a = NearDuplicateDetector(subset=["name"], threshold=0.9)
    b = NearDuplicateDetector(subset=["name"], threshold=0.9)
    assert a == b
    assert "NearDuplicateDetector" in repr(a)


def test_repeated_index_labels():
    """Ensure duplicate removal works with repeated index labels."""
    df = pd.DataFrame(
        {"name": ["Ana", "Ben", "Ana"]},
        index=[0, 0, 1]
    )

    result = NearDuplicateDetector().clean(df)

    assert result["name"].tolist() == ["Ana", "Ben"]
    assert result.index.tolist() == [0, 0]


def test_different_column_values():
    """Ensure different column values are not treated as duplicates."""
    df = pd.DataFrame({
        "first": ["Hello World", "Hello"],
        "second": ["Data", "World Data"]
    })

    result = NearDuplicateDetector().clean(df)

    assert result.equals(df)
