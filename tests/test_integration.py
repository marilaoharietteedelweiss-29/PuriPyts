"""Integration tests: the classes working together on real files."""

import pathlib

import pandas as pd

from puripyts import (CleaningPipeline, DuplicateRemover, MissingValueHandler,
                      OutlierHandler, TextNormalizer)

CSV = pathlib.Path(__file__).resolve().parent.parent / "data" / "sample_messy.csv"


def build_pipeline():
    return CleaningPipeline([
        TextNormalizer(columns=["city"], case="title"),
        DuplicateRemover(subset=["name", "city"]),
        OutlierHandler(method="iqr", action="remove"),
        MissingValueHandler(strategy="median"),
    ])


def test_csv_to_clean_dataframe():
    df = pd.read_csv(CSV)
    out = build_pipeline().run(df)
    assert out.shape == (8, 4)
    assert out["score"].max() == 92.5


def test_csv_round_trip(tmp_path):
    out = build_pipeline().run(pd.read_csv(CSV))
    path = tmp_path / "clean.csv"
    out.to_csv(path, index=False)
    again = pd.read_csv(path)
    assert len(again) == len(out)
    assert list(again.columns) == list(out.columns)


def test_text_column_missing_value_survives_median_fill():
    """median only fills numeric columns, so a missing city stays missing."""
    out = build_pipeline().run(pd.read_csv(CSV))
    assert out["city"].isna().sum() == 1


def test_adding_a_text_fill_step_removes_remaining_gaps():
    pipeline = build_pipeline() + MissingValueHandler("constant", fill_value="Unknown", columns=["city"])
    out = pipeline.run(pd.read_csv(CSV))
    assert out.isna().sum().sum() == 0


def test_pipeline_can_run_twice_with_same_result():
    df = pd.read_csv(CSV)
    p = build_pipeline()
    pd.testing.assert_frame_equal(p.run(df), p.run(df))


def test_cleaners_work_standalone_and_in_pipeline_the_same_way():
    df = pd.read_csv(CSV)
    alone = DuplicateRemover(subset=["name"]).clean(df)
    piped = CleaningPipeline([DuplicateRemover(subset=["name"])]).run(df)
    pd.testing.assert_frame_equal(alone, piped)


def test_report_rows_chain_together():
    p = build_pipeline()
    p.run(pd.read_csv(CSV))
    entries = p.report.entries
    for prev, nxt in zip(entries, entries[1:]):
        assert prev["rows_after"] == nxt["rows_before"]


def test_each_cleaner_log_records_last_run():
    df = pd.read_csv(CSV)
    p = build_pipeline()
    p.run(df)
    for cleaner in p:
        assert len(cleaner.log) == 1
    p.run(df)
    for cleaner in p:
        assert len(cleaner.log) == 2  # log grows across runs
