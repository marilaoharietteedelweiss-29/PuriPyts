"""Demo 2: running several cleaners in sequence and reading the report.

CleaningHistory does everything a basic "run a list of cleaners" pipeline
would, plus undo/replay/diff (see examples/03 for that part) - so there's
no separate pipeline class anymore, just this one.

Run from the project root:  python examples/02_pipeline_and_report.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from puripyts import CategoryNormalizer, CleaningHistory, NearDuplicateDetector

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def main():
    """Build a sequence of cleaners, run it, and look at the report it produces."""
    df = pd.read_csv(DATA, keep_default_na=False, na_values=[""])
    print("Before:", df.shape)

    history = CleaningHistory([
        NearDuplicateDetector(subset=["name"], threshold=0.85),
        CategoryNormalizer("status"),
    ])

    clean = history.run(df)
    print("\nAfter:", clean.shape)
    print(clean[["name", "status"]])

    print("\n" + history.report())

    # the + operator makes a new, longer sequence without touching the original
    extended = history + NearDuplicateDetector(subset=["name"], threshold=1.0)
    print(f"\nlen(history.cleaners) = {len(history.cleaners)}, "
          f"len((history + cleaner).cleaners) = {len(extended.cleaners)}")

    print("\nOriginal untouched:", df.shape == (10, 5))


if __name__ == "__main__":
    main()
