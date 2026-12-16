"""Tests for CategoryNormalizer."""

import pandas as pd
import pytest

from puripyts import CategoryNormalizer


def test_auto_mode_groups_similar_values_and_picks_most_common():
    df = pd.DataFrame({"status": ["active", "active", "Active", "n/a", "N/A"]})
    out = CategoryNormalizer("status", threshold=0.8).clean(df)
    # "active" shows up more than "Active", so it should win as the canonical spelling
    assert (out["status"] == "active").sum() == 3
    assert out["status"].nunique() == 2


def test_canonical_list_mode_snaps_to_provided_values():
    df = pd.DataFrame({"status": ["Active", "actve", "unknown-thing"]})
    out = CategoryNormalizer("status", canonical=["active", "inactive"], threshold=0.6).clean(df)
    assert out["status"].tolist()[0] == "active"
    assert out["status"].tolist()[1] == "active"  # typo close enough to "active"
    assert out["status"].tolist()[2] == "unknown-thing"  # too different, left alone


def test_mapping_property_reflects_last_run():
    df = pd.DataFrame({"status": ["active", "Active"]})
    normalizer = CategoryNormalizer("status", threshold=0.8)
    normalizer.clean(df)
    assert normalizer.mapping["Active"] == "active"


def test_missing_values_are_left_as_nan():
    df = pd.DataFrame({"status": ["active", None, "Active"]})
    out = CategoryNormalizer("status", threshold=0.8).clean(df)
    assert pd.isna(out["status"].iloc[1])


def test_column_not_found_raises():
    with pytest.raises(KeyError):
        CategoryNormalizer("missing_col").clean(pd.DataFrame({"a": [1]}))


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        CategoryNormalizer("status", threshold=0)


def test_original_df_not_modified():
    df = pd.DataFrame({"status": ["active", "Active"]})
    snapshot = df.copy()
    CategoryNormalizer("status", threshold=0.8).clean(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_repr_and_eq():
    a = CategoryNormalizer("status", threshold=0.8)
    b = CategoryNormalizer("status", threshold=0.8)
    assert a == b
    assert "CategoryNormalizer" in repr(a)


def test_preserves_missing_values():
    """Ensure missing values are preserved during normalization."""
    df = pd.DataFrame({
        "status": ["Active", "active", pd.NA, "ACTIVE", None]
    })

    cleaner = CategoryNormalizer(
        column="status",
        canonical=["Active"]
    )

    result = cleaner.clean(df)

    assert result["status"].isna().sum() == 2
    assert result["status"].dropna().tolist() == ["Active"] * 3
    assert cleaner.rows_affected == 2
