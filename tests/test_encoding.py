"""Tests for MojibakeFixer."""

import pandas as pd
import pytest

from puripyts import MojibakeFixer
from puripyts.encoding import _badness, fix_mojibake


def test_badness_is_zero_for_clean_text():
    assert _badness("hello world") == 0


def test_badness_flags_replacement_character():
    assert _badness("hello � world") > 0


def test_badness_flags_telltale_markers():
    assert _badness("cafÃ©") > 0


def test_fix_mojibake_repairs_known_example(mojibake_text):
    fixed = fix_mojibake(mojibake_text)
    assert fixed == "café naïve"


def test_fix_mojibake_leaves_clean_text_alone():
    assert fix_mojibake("hello world") == "hello world"


def test_fix_mojibake_leaves_non_strings_alone():
    assert fix_mojibake(42) == 42
    assert fix_mojibake(None) is None


def test_fix_mojibake_handles_empty_string():
    assert fix_mojibake("") == ""


def test_cleaner_fixes_a_text_column(mojibake_text):
    df = pd.DataFrame({"comment": [mojibake_text, "already fine"]})
    out = MojibakeFixer().clean(df)
    assert out["comment"].iloc[0] == "café naïve"
    assert out["comment"].iloc[1] == "already fine"


def test_cleaner_reports_how_many_values_changed(mojibake_text):
    cleaner = MojibakeFixer()
    df = pd.DataFrame({"comment": [mojibake_text, "already fine"]})
    cleaner.clean(df)
    assert cleaner.rows_affected == 1


def test_cleaner_respects_columns_argument(mojibake_text):
    df = pd.DataFrame({"a": [mojibake_text], "b": [mojibake_text]})
    out = MojibakeFixer(columns=["a"]).clean(df)
    assert out["a"].iloc[0] == "café naïve"
    assert out["b"].iloc[0] == mojibake_text  # untouched


def test_missing_column_raises():
    df = pd.DataFrame({"a": ["x"]})
    with pytest.raises(KeyError):
        MojibakeFixer(columns=["nope"]).clean(df)


def test_original_df_not_modified(mojibake_text):
    df = pd.DataFrame({"comment": [mojibake_text]})
    snapshot = df.copy()
    MojibakeFixer().clean(df)
    pd.testing.assert_frame_equal(df, snapshot)
