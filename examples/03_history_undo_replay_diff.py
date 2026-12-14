"""Demo 3: CleaningHistory - undo, undo-to-a-step, replay, and diff.

This is the feature that's actually new compared to just chaining
cleaners in a CleaningPipeline - see the README for why we built this.

Run from the project root:  python examples/03_history_undo_replay_diff.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from puripyts import CleaningHistory, IQROutlierDetector, MissingValueImputer, NearDuplicateDetector

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def main():
    """Apply a few steps, then undo, replay, and diff them."""
    df = pd.read_csv(DATA, keep_default_na=False, na_values=[""])
    print("Before:", df.shape)

    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), df)
    history.apply(IQROutlierDetector(columns=["score"]))
    history.apply(MissingValueImputer(strategy="median", columns=["age", "score"]))

    print(f"\nSteps applied: {len(history)}")
    for i, step in enumerate(history):
        print(f"  {i}. {step}")
    print("\n" + history.report())

    print("\n-- undo_last() --")
    restored = history.undo_last()
    print(f"{len(history)} step(s) left, {len(restored)} rows")

    print("\n-- undo_to(1) (back to right after step 0) --")
    restored = history.undo_to(1)
    print(f"{len(history)} step(s) left, {len(restored)} rows")

    history.apply(MissingValueImputer(strategy="median", columns=["age", "score"]))

    print("\n-- replay() on a fresh copy of the same data --")
    replayed = history.replay(df.copy())
    print(f"replayed has {len(replayed)} step(s), matches original: {replayed == history}")

    print("\n-- diff() against a history that used a different strategy --")
    # same two steps as the ORIGINAL run, so the only real difference is strategy
    different = CleaningHistory()
    different.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), df)
    different.apply(MissingValueImputer(strategy="mode", columns=["age", "score"]))  # different on purpose

    mismatches = history.diff(different)
    print(f"{len(mismatches)} mismatch(es) found (comparing against the 2-step version above):")
    for position, mine, theirs in mismatches:
        print(f"  step {position}: {mine!r}  !=  {theirs!r}")


if __name__ == "__main__":
    main()
