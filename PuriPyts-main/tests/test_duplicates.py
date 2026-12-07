"""Tests for DuplicateRemover."""

import pandas as pd
import pytest

from puripyts import BaseCleaner, DuplicateRemover


@pytest.fixture
def df():
    return pd.DataFrame({
        "id":   [1, 2, 2, 3, 3, 3],
        "name": ["a", "b", "b", "c", "c", "d"],
    })


def test_is_a_base_cleaner():
    assert isinstance(DuplicateRemover(), BaseCleaner)


def test_defaults():
    r = DuplicateRemover()
    assert r.keep == "first"
    assert r.subset is None


def test_invalid_keep():
    with pytest.raises(ValueError):
        DuplicateRemover(keep="middle")


def test_full_row_duplicates(df):
    out = DuplicateRemover().clean(df)
    assert len(out) == 4  # rows 2 and 4 are exact repeats


def test_subset(df):
    out = DuplicateRemover(subset=["id"]).clean(df)
    assert out["id"].tolist() == [1, 2, 3]


def test_keep_last(df):
    out = DuplicateRemover(subset=["id"], keep="last").clean(df)
    assert out.index.tolist() == [0, 2, 5]


def test_keep_false_removes_every_copy(df):
    out = DuplicateRemover(subset=["id"], keep=False).clean(df)
    assert out["id"].tolist() == [1]


def test_subset_is_copied_and_returned_as_copy():
    cols = ["id"]
    r = DuplicateRemover(subset=cols)
    cols.append("name")
    assert r.subset == ["id"]
    r.subset.append("zzz")
    assert r.subset == ["id"]


def test_original_not_modified(df):
    snapshot = df.copy()
    DuplicateRemover().clean(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_result_is_independent_copy(df):
    out = DuplicateRemover().clean(df)
    out.loc[out.index[0], "name"] = "changed"
    assert df.loc[0, "name"] == "a"


def test_find_duplicates_returns_all_copies_without_removing(df):
    found = DuplicateRemover(subset=["id"]).find_duplicates(df)
    assert found.index.tolist() == [1, 2, 3, 4, 5]
    assert len(df) == 6


def test_no_duplicates(df):
    unique = pd.DataFrame({"a": [1, 2, 3]})
    r = DuplicateRemover()
    assert len(r.clean(unique)) == 3
    assert r.rows_affected == 0


def test_log_and_rows_affected(df):
    r = DuplicateRemover()
    r.clean(df)
    assert r.rows_affected == 2
    assert r.log[-1] == "Removed 2 duplicate row(s)"


def test_empty_dataframe():
    out = DuplicateRemover().clean(pd.DataFrame({"a": []}))
    assert len(out) == 0


def test_non_dataframe_rejected():
    with pytest.raises(TypeError):
        DuplicateRemover().clean("abc")
    with pytest.raises(TypeError):
        DuplicateRemover().find_duplicates("abc")


def test_repr_and_eq():
    assert repr(DuplicateRemover(subset=["id"])) == "DuplicateRemover(subset=['id'], keep='first')"
    assert DuplicateRemover() == DuplicateRemover()
    assert DuplicateRemover() != DuplicateRemover(keep="last")
