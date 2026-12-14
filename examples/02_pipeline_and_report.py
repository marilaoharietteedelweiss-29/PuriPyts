"""Demo 2: chaining cleaners together in a CleaningPipeline.

Run from the project root:  python examples/02_pipeline_and_report.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from puripyts import (CleaningPipeline, IQROutlierDetector, MissingValueImputer,
                      NearDuplicateDetector)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def main():
    """Build a pipeline, run it, and look at the report it produces."""
    df = pd.read_csv(DATA, keep_default_na=False, na_values=[""])
    print("Before:", df.shape)

    pipeline = (
        CleaningPipeline()
        .add(NearDuplicateDetector(subset=["name"], threshold=0.85))
        .add(IQROutlierDetector(columns=["score"]))
        .add(MissingValueImputer(strategy="median", columns=["age", "score"]))
    )
    print("\nPipeline:", pipeline)

    clean = pipeline.run(df)
    print("\nAfter:", clean.shape)
    print(clean)

    print("\n" + str(pipeline.report))
    print("\nAs a DataFrame:")
    print(pipeline.report.summary().drop(columns="details"))

    # the + operator makes a new, longer pipeline without touching the original
    extended = pipeline + IQROutlierDetector(columns=["age"])
    print(f"\nlen(pipeline) = {len(pipeline)}, len(pipeline + cleaner) = {len(extended)}")

    print("\nOriginal untouched:", df.shape == (10, 5))


if __name__ == "__main__":
    main()
