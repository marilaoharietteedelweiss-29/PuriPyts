"""Demo 2: chaining cleaners in a CleaningPipeline and reading the report.

Run from the project root:  python examples/02_pipeline_and_report.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from puripyts import (CleaningPipeline, DuplicateRemover, MissingValueHandler,
                      OutlierHandler, TextNormalizer)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def main():
    """Build a pipeline, run it, and inspect the report."""
    df = pd.read_csv(DATA)
    print("Before:", df.shape, "| missing values:", int(df.isna().sum().sum()))

    pipeline = (
        CleaningPipeline()
        .add(TextNormalizer(columns=["city"], case="title"))
        .add(DuplicateRemover(subset=["name", "city"]))
        .add(OutlierHandler(method="iqr", action="remove"))
        .add(MissingValueHandler(strategy="median"))
    )
    print("\nPipeline:", pipeline)

    clean = pipeline.run(df)
    print("\nAfter:", clean.shape, "| missing values:", int(clean.isna().sum().sum()))
    print(clean)

    print("\n" + str(pipeline.report))
    print("\nReport as a DataFrame:")
    print(pipeline.report.summary().drop(columns="details"))

    # Order matters: dropping rows first changes what the later steps see
    reordered = CleaningPipeline([
        MissingValueHandler(strategy="drop"),
        TextNormalizer(columns=["city"], case="title"),
    ])
    print("\nSame data, different order (drop missing first):")
    print(reordered.run(df).shape, "rows remain")

    # The + operator builds new pipelines; the original is not changed
    extended = pipeline + DuplicateRemover(keep=False)
    print(f"\nlen(pipeline) = {len(pipeline)}, len(pipeline + cleaner) = {len(extended)}")

    # The original DataFrame is never modified
    print("Original untouched:", df.shape == (10, 4))

    # Save the cleaned data
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_clean.csv")
    clean.to_csv(out_path, index=False)
    print("Saved cleaned data to data/sample_clean.csv")


if __name__ == "__main__":
    main()
