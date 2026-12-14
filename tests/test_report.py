"""Tests for CleaningReport."""

from puripyts import CleaningReport


def test_starts_empty():
    report = CleaningReport()
    assert len(report) == 0
    assert "no steps recorded" in str(report)


def test_record_adds_an_entry():
    report = CleaningReport()
    report.record("SomeCleaner", 10, 8, changes=2, details="did a thing")
    assert len(report) == 1
    assert report.entries[0]["step"] == 1
    assert report.entries[0]["cleaner"] == "SomeCleaner"


def test_step_numbers_increase():
    report = CleaningReport()
    report.record("A", 10, 10)
    report.record("B", 10, 9)
    assert [e["step"] for e in report.entries] == [1, 2]


def test_entries_is_a_copy():
    report = CleaningReport()
    report.record("A", 10, 10)
    entries = report.entries
    entries.append({"fake": "entry"})
    assert len(report) == 1


def test_clear_resets_everything():
    report = CleaningReport()
    report.record("A", 10, 10)
    report.clear()
    assert len(report) == 0


def test_summary_is_a_dataframe():
    report = CleaningReport()
    report.record("A", 10, 8, changes=2, details="x")
    df = report.summary()
    assert list(df.columns) == ["step", "cleaner", "rows_before", "rows_after", "changes", "details"]
    assert len(df) == 1


def test_str_shows_row_count_change():
    report = CleaningReport()
    report.record("A", 10, 8, details="removed stuff")
    text = str(report)
    assert "Rows: 10 -> 8" in text
    assert "removed stuff" in text


def test_repr():
    report = CleaningReport()
    report.record("A", 10, 10)
    assert repr(report) == "CleaningReport(steps=1)"
