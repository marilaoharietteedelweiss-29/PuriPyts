"""Tests for TextNormalizer."""

import numpy as np
import pandas as pd
import pytest

from puripyts import BaseCleaner, TextNormalizer


@pytest.fixture
def df():
    return pd.DataFrame({
        "city": ["  CEBU   city ", "mandaue", None, "Lapu-Lapu"],
        "note": ["  Hello   World", "x", "y", "z"],
        "age":  [20, 21, 22, 23],
    })


def test_is_a_base_cleaner():
    assert isinstance(TextNormalizer(), BaseCleaner)


def test_defaults():
    t = TextNormalizer()
    assert t.case == "lower"
    assert t.columns is None


def test_invalid_case():
    with pytest.raises(ValueError):
        TextNormalizer(case="camel")


@pytest.mark.parametrize("case, expected", [
    ("lower", "cebu city"),
    ("upper", "CEBU CITY"),
    ("title", "Cebu City"),
    (None, "CEBU city"),
])
def test_cases(df, case, expected):
    out = TextNormalizer(columns=["city"], case=case).clean(df)
    assert out.loc[0, "city"] == expected


def test_spacing_is_fixed_for_every_case(df):
    out = TextNormalizer(columns=["note"], case=None).clean(df)
    assert out.loc[0, "note"] == "Hello World"


def test_tabs_and_newlines_become_single_spaces():
    out = TextNormalizer(case=None).clean(pd.DataFrame({"t": ["a\t\tb\n c"]}))
    assert out.loc[0, "t"] == "a b c"


def test_missing_values_are_preserved(df):
    out = TextNormalizer(columns=["city"]).clean(df)
    assert pd.isna(out.loc[2, "city"])


def test_numbers_untouched(df):
    out = TextNormalizer().clean(df)
    assert out["age"].tolist() == [20, 21, 22, 23]


def test_default_covers_all_text_columns(df):
    out = TextNormalizer(case="lower").clean(df)
    assert out.loc[0, "note"] == "hello world"
    assert out.loc[0, "city"] == "cebu city"


def test_columns_limit_scope(df):
    out = TextNormalizer(columns=["city"], case="upper").clean(df)
    assert out.loc[0, "note"] == "  Hello   World"  # untouched


def test_unknown_column_raises(df):
    with pytest.raises(KeyError):
        TextNormalizer(columns=["nope"]).clean(df)


def test_mixed_object_column_keeps_non_strings():
    df = pd.DataFrame({"m": pd.Series(["  A ", 5, np.nan], dtype=object)})
    out = TextNormalizer().clean(df)
    assert out.loc[0, "m"] == "a"
    assert out.loc[1, "m"] == 5


def test_strip_spaces_keeps_case(df):
    out = TextNormalizer().strip_spaces(df["city"])
    assert out[0] == "CEBU city"
    assert pd.isna(out[2])


def test_original_not_modified(df):
    snapshot = df.copy()
    TextNormalizer(case="upper").clean(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_log_and_rows_affected(df):
    t = TextNormalizer(columns=["city"], case="lower")
    t.clean(df)
    # "  CEBU   city " and "Lapu-Lapu" change; "mandaue" and NaN do not
    assert t.rows_affected == 2
    assert t.log[-1] == "Normalized 2 text value(s)"


def test_already_clean_data_reports_zero():
    t = TextNormalizer()
    t.clean(pd.DataFrame({"a": ["x", "y"]}))
    assert t.rows_affected == 0


def test_columns_property_is_copy():
    t = TextNormalizer(columns=["a"])
    t.columns.append("b")
    assert t.columns == ["a"]


def test_non_dataframe_rejected():
    with pytest.raises(TypeError):
        TextNormalizer().clean(["a"])


def test_repr_and_eq():
    assert repr(TextNormalizer(columns=["c"], case="title")) == \
        "TextNormalizer(columns=['c'], case='title')"
    assert TextNormalizer() == TextNormalizer()
    assert TextNormalizer() != TextNormalizer(case="upper")
