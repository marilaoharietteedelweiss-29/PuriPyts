"""Tests for CleaningReport."""

import pandas as pd

from puripyts import CleaningReport


def test_starts_empty():
    r = CleaningReport()
    assert len(r) == 0
    assert r.entries == []
    assert repr(r) == "CleaningReport(steps=0)"


def test_empty_str():
    assert "no steps recorded" in str(CleaningReport())


def test_record_adds_numbered_entries():
    r = CleaningReport()
    r.record("A", 10, 8, changes=2, details="did A")
    r.record("B", 8, 8, changes=0, details="did B")
    assert len(r) == 2
    assert [e["step"] for e in r.entries] == [1, 2]
    assert r.entries[0] == {
        "step": 1, "cleaner": "A", "rows_before": 10,
        "rows_after": 8, "changes": 2, "details": "did A",
    }


def test_entries_is_a_copy():
    r = CleaningReport()
    r.record("A", 1, 1)
    r.entries[0]["cleaner"] = "hacked"
    r.entries.append({})
    assert r.entries[0]["cleaner"] == "A"
    assert len(r) == 1


def test_clear():
    r = CleaningReport()
    r.record("A", 1, 1)
    r.clear()
    assert len(r) == 0


def test_summary_dataframe():
    r = CleaningReport()
    r.record("A", 10, 8, changes=2, details="x")
    s = r.summary()
    assert isinstance(s, pd.DataFrame)
    assert list(s.columns) == ["step", "cleaner", "rows_before", "rows_after", "changes", "details"]
    assert s.loc[0, "rows_after"] == 8


def test_summary_of_empty_report_has_columns():
    s = CleaningReport().summary()
    assert s.empty and "cleaner" in s.columns


def test_str_lists_steps_and_row_totals():
    r = CleaningReport()
    r.record("A", 10, 8, details="did A")
    r.record("B", 8, 7, details="did B")
    text = str(r)
    assert "1. A" in text and "did A" in text
    assert "2. B" in text and "did B" in text
    assert "Rows: 10 -> 7" in text
