"""Tests for CleaningPipeline."""

import pandas as pd
import pytest

from puripyts import (CleaningPipeline, CleaningReport, DuplicateRemover,
                      MissingValueHandler, OutlierHandler, TextNormalizer)


def test_empty_pipeline_returns_same_data(messy_df):
    p = CleaningPipeline()
    out = p.run(messy_df)
    pd.testing.assert_frame_equal(out, messy_df)
    assert len(p) == 0


def test_init_with_list():
    p = CleaningPipeline([DuplicateRemover(), MissingValueHandler()])
    assert len(p) == 2


def test_add_returns_self_for_chaining():
    p = CleaningPipeline()
    assert p.add(DuplicateRemover()) is p
    p.add(MissingValueHandler()).add(TextNormalizer())
    assert len(p) == 3


def test_add_rejects_non_cleaner():
    with pytest.raises(TypeError):
        CleaningPipeline().add("not a cleaner")
    with pytest.raises(TypeError):
        CleaningPipeline(["nope"])


def test_run_rejects_non_dataframe():
    with pytest.raises(TypeError):
        CleaningPipeline().run([1, 2])


def test_cleaners_property_is_copy():
    p = CleaningPipeline([DuplicateRemover()])
    p.cleaners.append(MissingValueHandler())
    assert len(p) == 1


def test_runs_cleaners_in_order(messy_df):
    p = CleaningPipeline([TextNormalizer(columns=["city"], case="title"),
                          DuplicateRemover(subset=["name", "city"])])
    p.run(messy_df)
    names = [e["cleaner"] for e in p.report.entries]
    assert names == ["TextNormalizer", "DuplicateRemover"]


def test_order_matters():
    df = pd.DataFrame({"city": ["Cebu", " cebu"]})
    normalize_first = CleaningPipeline([TextNormalizer(case="title"), DuplicateRemover()])
    dedupe_first = CleaningPipeline([DuplicateRemover(), TextNormalizer(case="title")])
    assert len(normalize_first.run(df)) == 1
    assert len(dedupe_first.run(df)) == 2


def test_full_pipeline_result(messy_df):
    p = CleaningPipeline()
    p.add(TextNormalizer(columns=["city"], case="title"))
    p.add(DuplicateRemover(subset=["name", "city"]))
    p.add(OutlierHandler(method="iqr", action="remove"))
    p.add(MissingValueHandler(strategy="median"))
    out = p.run(messy_df)

    assert len(out) == 8
    assert out["age"].isna().sum() == 0
    assert out["score"].isna().sum() == 0
    assert out["score"].max() < 999
    assert set(out["city"].dropna()) == {"Cebu City", "Mandaue", "Lapu-Lapu", "Talisay City"}


def test_report_matches_each_step(messy_df):
    p = CleaningPipeline([
        TextNormalizer(columns=["city"], case="title"),
        DuplicateRemover(subset=["name", "city"]),
        OutlierHandler(),
        MissingValueHandler("median"),
    ])
    p.run(messy_df)
    s = p.report.summary()
    assert s["rows_before"].tolist() == [10, 10, 9, 8]
    assert s["rows_after"].tolist() == [10, 9, 8, 8]
    assert s["changes"].tolist() == [9, 1, 1, 3]
    assert "Rows: 10 -> 8" in str(p.report)


def test_original_dataframe_not_modified(messy_df):
    snapshot = messy_df.copy()
    CleaningPipeline([TextNormalizer(), DuplicateRemover(),
                      OutlierHandler(action="cap"), MissingValueHandler()]).run(messy_df)
    pd.testing.assert_frame_equal(messy_df, snapshot)


def test_report_resets_on_every_run(messy_df):
    p = CleaningPipeline([DuplicateRemover()])
    p.run(messy_df)
    p.run(messy_df)
    assert len(p.report) == 1


def test_report_is_a_cleaning_report():
    assert isinstance(CleaningPipeline().report, CleaningReport)


def test_report_uses_custom_cleaner_name(messy_df):
    p = CleaningPipeline([DuplicateRemover(name="Dedupe")])
    p.run(messy_df)
    assert p.report.entries[0]["cleaner"] == "Dedupe"


def test_add_operator_with_cleaner_returns_new_pipeline():
    p = CleaningPipeline([DuplicateRemover()])
    q = p + MissingValueHandler()
    assert len(p) == 1 and len(q) == 2
    assert q is not p


def test_add_operator_with_pipeline():
    a = CleaningPipeline([DuplicateRemover()])
    b = CleaningPipeline([MissingValueHandler(), TextNormalizer()])
    assert len(a + b) == 3


def test_add_operator_with_bad_type():
    with pytest.raises(TypeError):
        CleaningPipeline() + 5


def test_len_iter_getitem():
    d, m = DuplicateRemover(), MissingValueHandler()
    p = CleaningPipeline([d, m])
    assert len(p) == 2
    assert list(p) == [d, m]
    assert p[0] is d and p[-1] is m


def test_repr():
    p = CleaningPipeline([DuplicateRemover()])
    assert repr(p) == "CleaningPipeline([DuplicateRemover(subset=None, keep='first')])"


def test_pipeline_accepts_any_basecleaner_subclass(messy_df):
    """Polymorphism: a user-defined cleaner works without changing the pipeline."""
    from puripyts import BaseCleaner

    class DropColumn(BaseCleaner):
        def clean(self, df):
            self._check_df(df)
            self._record(1, "Dropped column 'age'")
            return df.drop(columns=["age"])

    out = CleaningPipeline([DropColumn(), DuplicateRemover()]).run(messy_df)
    assert "age" not in out.columns
