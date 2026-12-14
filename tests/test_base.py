"""Tests for BaseCleaner itself, using a tiny throwaway subclass."""

import pandas as pd
import pytest

from puripyts import BaseCleaner


class _DropColumn(BaseCleaner):
    """Minimal cleaner just for exercising BaseCleaner's shared logic."""

    def __init__(self, column, name=None):
        super().__init__(name)
        self._column = column

    def _params(self):
        return {"column": self._column}

    def clean(self, df):
        self._check_df(df)
        self._record(1, f"Dropped column '{self._column}'")
        return df.drop(columns=[self._column])


def test_cant_instantiate_base_cleaner_directly():
    with pytest.raises(TypeError):
        BaseCleaner()


def test_default_name_is_class_name():
    assert _DropColumn("age").name == "_DropColumn"


def test_custom_name():
    assert _DropColumn("age", name="MyDropper").name == "MyDropper"


def test_name_setter_rejects_blank():
    cleaner = _DropColumn("age")
    with pytest.raises(ValueError):
        cleaner.name = "   "


def test_log_starts_empty():
    assert _DropColumn("age").log == []


def test_log_is_a_copy():
    cleaner = _DropColumn("age")
    cleaner.clean(pd.DataFrame({"age": [1]}))
    log = cleaner.log
    log.append("sneaky")
    assert cleaner.log != log


def test_clean_records_rows_affected_and_log(messy_df):
    cleaner = _DropColumn("age")
    cleaner.clean(messy_df)
    assert cleaner.rows_affected == 1
    assert "Dropped column 'age'" in cleaner.log[-1]


def test_call_is_same_as_clean(messy_df):
    cleaner = _DropColumn("age")
    out = cleaner(messy_df)
    assert "age" not in out.columns


def test_check_df_rejects_non_dataframe():
    with pytest.raises(TypeError):
        _DropColumn("age").clean([1, 2, 3])


def test_repr_shows_params():
    assert repr(_DropColumn("age")) == "_DropColumn(column='age')"


def test_eq_same_type_same_params():
    assert _DropColumn("age") == _DropColumn("age")


def test_eq_different_params():
    assert _DropColumn("age") != _DropColumn("score")


def test_eq_different_type():
    assert _DropColumn("age") != "not a cleaner"


def test_not_hashable():
    with pytest.raises(TypeError):
        hash(_DropColumn("age"))
