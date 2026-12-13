"""Demo 5: CleaningHistory - undo, undo-to-a-step, replay, and diff.

Run from the project root:  python examples/05_history_and_undo.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from puripyts import CleaningHistory, DuplicateRemover, MissingValueHandler, TextNormalizer

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def main():
    """Apply a few cleaning steps, then undo, replay, and diff them."""
    df = pd.read_csv(DATA)
    print("Before:", df.shape)

    history = CleaningHistory()
    history.apply(TextNormalizer(columns=["city"], case="title"), df)
    history.apply(DuplicateRemover(subset=["name", "city"]))
    history.apply(MissingValueHandler(strategy="median"))

    print(f"\nSteps applied: {len(history)}")
    for i, step in enumerate(history):
        print(f"  {i}. {step}")

    print("\n" + history.report())

    # Undo just the last step
    restored = history.undo_last()
    print(f"\nAfter undo_last(): {len(history)} step(s) remain, {len(restored)} rows")

    # Undo all the way back to right after the first step
    restored = history.undo_to(1)
    print(f"After undo_to(1): {len(history)} step(s) remain, {restored['age'].isna().sum()} missing ages")

    # Re-apply a step, then replay the whole sequence on a different dataset
    history.apply(MissingValueHandler(strategy="median"))
    other_df = df.copy()
    replayed = history.replay(other_df)
    print(f"\nreplay() on a copy of the data produced {len(replayed)} step(s), "
          f"same result: {replayed == history}")

    # diff() shows exactly where two histories disagree
    different = CleaningHistory()
    different.apply(TextNormalizer(columns=["city"], case="title"), df)
    different.apply(DuplicateRemover(subset=["name", "city"]))
    different.apply(MissingValueHandler(strategy="mode"))  # different strategy on purpose

    mismatches = history.diff(different)
    print(f"\ndiff() against a history that used a different strategy: {len(mismatches)} mismatch(es)")
    for position, mine, theirs in mismatches:
        print(f"  step {position}: {mine!r}  !=  {theirs!r}")


if __name__ == "__main__":
    main()
