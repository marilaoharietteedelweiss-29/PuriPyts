"""Tests for CleaningHistory and CleaningStep."""

import pandas as pd
import pytest

from puripyts import (CleaningHistory, CleaningPipeline, CleaningStep,
                      DuplicateRemover, MissingValueHandler, TextNormalizer)


def test_history_is_a_pipeline():
    assert isinstance(CleaningHistory(), CleaningPipeline)


def test_apply_requires_a_dataframe_the_first_time():
    with pytest.raises(ValueError):
        CleaningHistory().apply(DuplicateRemover())


def test_apply_runs_cleaner_and_returns_result(messy_df):
    history = CleaningHistory()
    out = history.apply(TextNormalizer(columns=["city"], case="title"), messy_df)
    assert len(history) == 1
    assert history.current is out


def test_apply_chains_without_passing_df_again(messy_df):
    history = CleaningHistory()
    history.apply(TextNormalizer(columns=["city"], case="title"), messy_df)
    out = history.apply(DuplicateRemover(subset=["name", "city"]))
    assert len(out) == 9
    assert len(history) == 2


def test_run_behaves_like_pipeline_but_keeps_steps(messy_df):
    history = CleaningHistory([DuplicateRemover(subset=["name", "city"]),
                               MissingValueHandler(strategy="median")])
    out = history.run(messy_df)
    assert len(history) == 2
    assert out["age"].isna().sum() == 0


def test_undo_last_restores_previous_state(messy_df):
    history = CleaningHistory()
    history.apply(TextNormalizer(columns=["city"], case="title"), messy_df)
    before_dedupe = history.current.copy()
    history.apply(DuplicateRemover(subset=["name", "city"]))
    assert len(history) == 2

    restored = history.undo_last()
    pd.testing.assert_frame_equal(restored, before_dedupe)
    assert len(history) == 1


def test_undo_last_raises_when_nothing_to_undo():
    with pytest.raises(IndexError):
        CleaningHistory().undo_last()


def test_undo_to_rolls_back_several_steps(messy_df):
    history = CleaningHistory()
    history.apply(TextNormalizer(columns=["city"], case="title"), messy_df)
    history.apply(DuplicateRemover(subset=["name", "city"]))
    history.apply(MissingValueHandler(strategy="median"))
    assert len(history) == 3

    restored = history.undo_to(1)
    assert len(history) == 1
    assert restored["age"].isna().sum() > 0  # the missing-value step was undone


def test_undo_to_zero_undoes_everything(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    restored = history.undo_to(0)
    assert len(history) == 0
    pd.testing.assert_frame_equal(restored, messy_df)


def test_undo_to_rejects_out_of_range_index(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(), messy_df)
    with pytest.raises(ValueError):
        history.undo_to(5)
    with pytest.raises(ValueError):
        history.undo_to(-1)


def test_replay_runs_same_steps_on_new_data(messy_df, numbers_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    history.apply(MissingValueHandler(strategy="median"))

    other_df = messy_df.copy()
    replayed = history.replay(other_df)

    assert isinstance(replayed, CleaningHistory)
    assert len(replayed) == len(history)
    assert replayed.current["age"].isna().sum() == 0


def test_replay_does_not_touch_original_history(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    original_len = len(history)
    original_current = history.current.copy()

    history.replay(messy_df.copy())

    assert len(history) == original_len
    pd.testing.assert_frame_equal(history.current, original_current)


def test_replay_preserves_original_steps_messages_after_reuse(messy_df):
    """Reusing the same cleaner instance during replay must not corrupt old step messages."""
    dedupe = DuplicateRemover(subset=["name", "city"])
    history = CleaningHistory()
    history.apply(dedupe, messy_df)
    original_message = history[0].message

    different_df = pd.DataFrame({"name": ["A", "A", "B"], "city": ["x", "x", "y"]})
    history.replay(different_df)

    assert history[0].message == original_message


def test_step_repr_and_message(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    step = history[0]
    assert isinstance(step, CleaningStep)
    assert "DuplicateRemover" in repr(step)
    assert "duplicate" in step.message.lower()


def test_report_reads_like_pipeline_report(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    assert "Cleaning Report" in history.report()


def test_report_reflects_undo(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    history.apply(MissingValueHandler(strategy="median"))
    history.undo_last()
    assert len(history.report().splitlines()) < 6  # back down to one step's worth of lines


def test_diff_detects_matching_histories(messy_df):
    a = CleaningHistory()
    a.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    b = CleaningHistory()
    b.apply(DuplicateRemover(subset=["name", "city"]), messy_df.copy())
    assert a.diff(b) == []
    assert a == b


def test_diff_detects_mismatched_histories(messy_df):
    a = CleaningHistory()
    a.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    b = CleaningHistory()
    b.apply(MissingValueHandler(strategy="median"), messy_df)

    mismatches = a.diff(b)
    assert len(mismatches) == 1
    position, mine, theirs = mismatches[0]
    assert position == 0
    assert mine.cleaner == DuplicateRemover(subset=["name", "city"])
    assert theirs.cleaner == MissingValueHandler(strategy="median")
    assert a != b


def test_diff_rejects_non_history():
    with pytest.raises(TypeError):
        CleaningHistory().diff("not a history")


def test_len_iter_getitem(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    history.apply(MissingValueHandler(strategy="median"))
    assert len(history) == 2
    assert [s.cleaner.name for s in history] == ["DuplicateRemover", "MissingValueHandler"]
    assert history[0].cleaner.name == "DuplicateRemover"
    assert history[-1].cleaner.name == "MissingValueHandler"


def test_history_repr(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    assert repr(history).startswith("CleaningHistory([DuplicateRemover")


def test_step_undo_does_not_mutate_stored_snapshot(messy_df):
    history = CleaningHistory()
    history.apply(DuplicateRemover(subset=["name", "city"]), messy_df)
    step = history[0]
    snapshot_once = step.undo()
    snapshot_once.iloc[0, 0] = "mutated"
    snapshot_twice = step.undo()
    assert snapshot_twice.iloc[0, 0] != "mutated"
