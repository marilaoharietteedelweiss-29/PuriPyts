"""Tests for CleaningPipeline."""

import pandas as pd
import pytest

from puripyts import (BaseCleaner, CleaningPipeline, CleaningReport,
                      IQROutlierDetector, MissingValueImputer, NearDuplicateDetector)


def test_empty_pipeline_returns_same_data(messy_df):
    p = CleaningPipeline()
    out = p.run(messy_df)
    pd.testing.assert_frame_equal(out, messy_df)
    assert len(p) == 0


def test_init_with_list():
    p = CleaningPipeline([NearDuplicateDetector(), MissingValueImputer()])
    assert len(p) == 2


def test_add_returns_self_for_chaining():
    p = CleaningPipeline()
    assert p.add(NearDuplicateDetector()) is p
    p.add(MissingValueImputer()).add(IQROutlierDetector())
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
    p = CleaningPipeline([NearDuplicateDetector()])
    p.cleaners.append(MissingValueImputer())
    assert len(p) == 1


def test_runs_cleaners_in_order(messy_df):
    p = CleaningPipeline([
        NearDuplicateDetector(subset=["name"], threshold=0.85),
        MissingValueImputer(strategy="median"),
    ])
    p.run(messy_df)
    names = [e["cleaner"] for e in p.report.entries]
    assert names == ["NearDuplicateDetector", "MissingValueImputer"]


def test_full_pipeline_result(messy_df):
    p = CleaningPipeline()
    p.add(NearDuplicateDetector(subset=["name"], threshold=0.85))
    p.add(IQROutlierDetector(columns=["score"]))
    p.add(MissingValueImputer(strategy="median"))
    out = p.run(messy_df)

    assert len(out) < len(messy_df)
    assert out["age"].isna().sum() == 0
    assert out["score"].isna().sum() == 0


def test_report_matches_each_step(messy_df):
    p = CleaningPipeline([
        NearDuplicateDetector(subset=["name"], threshold=0.85),
        MissingValueImputer(strategy="median"),
    ])
    p.run(messy_df)
    s = p.report.summary()
    assert s["rows_before"].tolist()[0] == 10
    assert "Rows: 10 ->" in str(p.report)


def test_original_dataframe_not_modified(messy_df):
    snapshot = messy_df.copy()
    CleaningPipeline([NearDuplicateDetector(), MissingValueImputer()]).run(messy_df)
    pd.testing.assert_frame_equal(messy_df, snapshot)


def test_report_resets_on_every_run(messy_df):
    p = CleaningPipeline([NearDuplicateDetector()])
    p.run(messy_df)
    p.run(messy_df)
    assert len(p.report) == 1


def test_report_is_a_cleaning_report():
    assert isinstance(CleaningPipeline().report, CleaningReport)


def test_report_uses_custom_cleaner_name(messy_df):
    p = CleaningPipeline([NearDuplicateDetector(name="Dedupe")])
    p.run(messy_df)
    assert p.report.entries[0]["cleaner"] == "Dedupe"


def test_add_operator_with_cleaner_returns_new_pipeline():
    p = CleaningPipeline([NearDuplicateDetector()])
    q = p + MissingValueImputer()
    assert len(p) == 1 and len(q) == 2
    assert q is not p


def test_add_operator_with_pipeline():
    a = CleaningPipeline([NearDuplicateDetector()])
    b = CleaningPipeline([MissingValueImputer(), IQROutlierDetector()])
    assert len(a + b) == 3


def test_add_operator_with_bad_type():
    with pytest.raises(TypeError):
        CleaningPipeline() + 5


def test_len_iter_getitem():
    d, m = NearDuplicateDetector(), MissingValueImputer()
    p = CleaningPipeline([d, m])
    assert len(p) == 2
    assert list(p) == [d, m]
    assert p[0] is d and p[-1] is m


def test_repr():
    p = CleaningPipeline([NearDuplicateDetector()])
    assert repr(p).startswith("CleaningPipeline([NearDuplicateDetector(")


def test_pipeline_accepts_any_basecleaner_subclass(messy_df):
    """Polymorphism: a user-defined cleaner works without changing the pipeline."""

    class DropColumn(BaseCleaner):
        def clean(self, df):
            self._check_df(df)
            self._record(1, "Dropped column 'age'")
            return df.drop(columns=["age"])

    out = CleaningPipeline([DropColumn(), NearDuplicateDetector()]).run(messy_df)
    assert "age" not in out.columns
