"""Tests for CleaningHistory and CleaningStep."""

import pandas as pd
import pytest

from puripyts import (BaseCleaner, CategoryNormalizer, CleaningHistory,
                      CleaningStep, MarkupStripper, NearDuplicateDetector)


def test_add_returns_self_for_chaining():
    history = CleaningHistory()
    assert history.add(NearDuplicateDetector()) is history
    history.add(CategoryNormalizer("status")).add(MarkupStripper())
    assert len(history.cleaners) == 3


def test_add_rejects_non_cleaner():
    with pytest.raises(TypeError):
        CleaningHistory().add("not a cleaner")
    with pytest.raises(TypeError):
        CleaningHistory(["nope"])


def test_cleaners_property_is_copy():
    history = CleaningHistory([NearDuplicateDetector()])
    history.cleaners.append(CategoryNormalizer("status"))
    assert len(history.cleaners) == 1


def test_run_rejects_non_dataframe():
    with pytest.raises(TypeError):
        CleaningHistory().run([1, 2])


def test_apply_requires_a_dataframe_the_first_time():
    with pytest.raises(ValueError):
        CleaningHistory().apply(NearDuplicateDetector())


def test_apply_runs_cleaner_and_returns_result(messy_df):
    history = CleaningHistory()
    out = history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    assert len(history) == 1
    assert history.current is out


def test_apply_chains_without_passing_df_again(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    out = history.apply(CategoryNormalizer("status"))
    assert out["status"].nunique() == 4  # active/inactive/n-a/not-applicable
    assert len(history) == 2


def test_run_behaves_like_a_one_shot_version_of_apply(messy_df):
    history = CleaningHistory([
        NearDuplicateDetector(subset=["name"], threshold=0.85),
        CategoryNormalizer("status"),
    ])
    out = history.run(messy_df)
    assert len(history) == 2
    assert out["status"].nunique() == 4


def test_run_resets_any_previous_steps(messy_df):
    history = CleaningHistory([NearDuplicateDetector(subset=["name"], threshold=0.85)])
    history.run(messy_df)
    history.run(messy_df)
    assert len(history) == 1


def test_undo_last_restores_previous_state(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    before_normalize = history.current.copy()
    history.apply(CategoryNormalizer("status"))
    assert len(history) == 2

    restored = history.undo_last()
    pd.testing.assert_frame_equal(restored, before_normalize)
    assert len(history) == 1


def test_undo_last_raises_when_nothing_to_undo():
    with pytest.raises(IndexError):
        CleaningHistory().undo_last()


def test_undo_to_rolls_back_several_steps(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    history.apply(CategoryNormalizer("status"))
    history.apply(MarkupStripper(columns=["name"]))
    assert len(history) == 3

    restored = history.undo_to(1)
    assert len(history) == 1
    assert "Active" in restored["status"].values  # the normalize step was undone


def test_undo_to_zero_undoes_everything(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    restored = history.undo_to(0)
    assert len(history) == 0
    pd.testing.assert_frame_equal(restored, messy_df)


def test_undo_to_rejects_out_of_range_index(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(), messy_df)
    with pytest.raises(ValueError):
        history.undo_to(5)
    with pytest.raises(ValueError):
        history.undo_to(-1)


def test_replay_runs_same_steps_on_new_data(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    history.apply(CategoryNormalizer("status"))

    replayed = history.replay(messy_df.copy())

    assert isinstance(replayed, CleaningHistory)
    assert len(replayed) == len(history)
    assert replayed.current["status"].nunique() == 4


def test_replay_does_not_touch_original_history(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    original_len = len(history)
    original_current = history.current.copy()

    history.replay(messy_df.copy())

    assert len(history) == original_len
    pd.testing.assert_frame_equal(history.current, original_current)


def test_replay_preserves_original_steps_messages_after_reuse(messy_df):
    """Reusing the same cleaner instance during replay must not corrupt old step messages."""
    detector = NearDuplicateDetector(subset=["name"], threshold=0.85)
    history = CleaningHistory()
    history.apply(detector, messy_df)
    original_message = history[0].message

    different_df = pd.DataFrame({"name": ["A", "A", "B"]})
    history.replay(different_df)

    assert history[0].message == original_message


def test_step_repr_and_message(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    step = history[0]
    assert isinstance(step, CleaningStep)
    assert "NearDuplicateDetector" in repr(step)
    assert "duplicate" in step.message.lower()


def test_report_reads_like_a_run_log(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    assert "Cleaning Report" in history.report()


def test_diff_detects_matching_histories(messy_df):
    a = CleaningHistory()
    a.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    b = CleaningHistory()
    b.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df.copy())
    assert a.diff(b) == []
    assert a == b


def test_diff_detects_mismatched_histories(messy_df):
    a = CleaningHistory()
    a.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    b = CleaningHistory()
    b.apply(CategoryNormalizer("status"), messy_df)

    mismatches = a.diff(b)
    assert len(mismatches) == 1
    position, mine, theirs = mismatches[0]
    assert position == 0
    assert mine.cleaner == NearDuplicateDetector(subset=["name"], threshold=0.85)
    assert theirs.cleaner == CategoryNormalizer("status")
    assert a != b


def test_diff_rejects_non_history():
    with pytest.raises(TypeError):
        CleaningHistory().diff("not a history")


def test_len_iter_getitem(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    history.apply(CategoryNormalizer("status"))
    assert len(history) == 2
    assert [s.cleaner.name for s in history] == ["NearDuplicateDetector", "CategoryNormalizer"]
    assert history[0].cleaner.name == "NearDuplicateDetector"
    assert history[-1].cleaner.name == "CategoryNormalizer"


def test_add_operator_with_cleaner_returns_new_history():
    a = CleaningHistory([NearDuplicateDetector()])
    b = a + CategoryNormalizer("status")
    assert len(a.cleaners) == 1 and len(b.cleaners) == 2
    assert b is not a


def test_add_operator_with_history():
    a = CleaningHistory([NearDuplicateDetector()])
    b = CleaningHistory([CategoryNormalizer("status"), MarkupStripper()])
    assert len(a + b) == 0  # nothing has RUN yet on the combined history
    assert len((a + b).cleaners) == 3


def test_add_operator_with_bad_type():
    with pytest.raises(TypeError):
        CleaningHistory() + 5


def test_history_repr(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    assert repr(history).startswith("CleaningHistory([NearDuplicateDetector")


def test_step_undo_does_not_mutate_stored_snapshot(messy_df):
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), messy_df)
    step = history[0]
    snapshot_once = step.undo()
    snapshot_once.iloc[0, 0] = "mutated"
    snapshot_twice = step.undo()
    assert snapshot_twice.iloc[0, 0] != "mutated"


def test_accepts_any_basecleaner_subclass(messy_df):
    """Polymorphism: a user-defined cleaner works without changing CleaningHistory at all."""

    class DropColumn(BaseCleaner):
        def clean(self, df):
            self._check_df(df)
            self._record(1, "Dropped column 'age'")
            return df.drop(columns=["age"])

    history = CleaningHistory([DropColumn(), NearDuplicateDetector()])
    out = history.run(messy_df)
    assert "age" not in out.columns
