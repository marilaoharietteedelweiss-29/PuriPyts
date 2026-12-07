"""Tests for BaseCleaner (abstract parent class)."""

import pandas as pd
import pytest

from puripyts import BaseCleaner, DuplicateRemover


class Dummy(BaseCleaner):
    """Minimal concrete cleaner used to test the base class."""

    def __init__(self, flag=1, name=None):
        super().__init__(name)
        self.flag = flag

    def _params(self):
        return {"flag": self.flag}

    def clean(self, df):
        self._check_df(df)
        self._record(len(df), "dummy ran")
        return df.copy()


def test_cannot_instantiate_abstract_class():
    with pytest.raises(TypeError):
        BaseCleaner()


def test_subclass_without_clean_cannot_be_created():
    class Broken(BaseCleaner):
        pass

    with pytest.raises(TypeError):
        Broken()


def test_default_name_is_class_name():
    assert Dummy().name == "Dummy"


def test_custom_name():
    assert Dummy(name="mine").name == "mine"


def test_name_setter_strips_and_updates():
    d = Dummy()
    d.name = "  renamed  "
    assert d.name == "renamed"


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_name_setter_rejects_invalid(bad):
    with pytest.raises(ValueError):
        Dummy().name = bad


def test_log_is_a_copy():
    d = Dummy()
    d.clean(pd.DataFrame({"a": [1]}))
    d.log.append("tamper")
    assert d.log == ["dummy ran"]


def test_log_and_rows_affected_after_clean():
    d = Dummy()
    d.clean(pd.DataFrame({"a": [1, 2, 3]}))
    assert d.rows_affected == 3
    assert d.log == ["dummy ran"]


def test_properties_are_read_only():
    d = Dummy()
    with pytest.raises(AttributeError):
        d.log = []
    with pytest.raises(AttributeError):
        d.rows_affected = 5


def test_check_df_rejects_non_dataframe():
    with pytest.raises(TypeError):
        Dummy().clean([1, 2, 3])


def test_call_runs_clean():
    df = pd.DataFrame({"a": [1, 2]})
    assert Dummy()(df).equals(df)


def test_repr_shows_params():
    assert repr(Dummy(flag=7)) == "Dummy(flag=7)"


def test_eq_same_type_same_params():
    assert Dummy(1) == Dummy(1)


def test_eq_different_params():
    assert Dummy(1) != Dummy(2)


def test_eq_different_type_same_params():
    assert Dummy() != DuplicateRemover()


def test_eq_with_non_cleaner_is_false():
    assert Dummy() != "Dummy"


def test_cleaners_are_unhashable():
    with pytest.raises(TypeError):
        hash(Dummy())
