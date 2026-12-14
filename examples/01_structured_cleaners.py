"""Demo 1: the structured-data cleaners, used one at a time.

Run from the project root:  python examples/01_structured_cleaners.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from puripyts import (CategoryNormalizer, DateAmbiguityScanner, IQROutlierDetector,
                      MissingValueImputer, NearDuplicateDetector, ZScoreOutlierDetector)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def main():
    """Run each cleaner on its own so you can see exactly what it does."""
    # keep_default_na=False so messy strings like "n/a"/"N/A" stay as text instead
    # of silently turning into real NaN (pandas treats those as missing by default -
    # we only want *blank cells* to count as missing here)
    df = pd.read_csv(DATA, keep_default_na=False, na_values=[""])
    print("Loaded:", df.shape)
    print(df)

    print("\n--- NearDuplicateDetector (catches typos/case, not just exact dupes) ---")
    detector = NearDuplicateDetector(subset=["name"], threshold=0.85)
    print("Groups found:", detector.find_duplicates(df))
    print(detector.clean(df)[["name"]])

    print("\n--- CategoryNormalizer (figures out the canonical spelling itself) ---")
    normalizer = CategoryNormalizer("status")  # default threshold (0.8) is enough here
    clean_status = normalizer.clean(df)
    print(clean_status[["status"]].drop_duplicates())
    print("What got mapped to what:", normalizer.mapping)

    print("\n--- IQROutlierDetector vs ZScoreOutlierDetector on 'score' ---")
    iqr = IQROutlierDetector(columns=["score"])
    z = ZScoreOutlierDetector(columns=["score"], threshold=2.0)
    print("IQR bounds:   ", iqr.get_bounds(df["score"]))
    print("Z-score bounds:", z.get_bounds(df["score"]))
    print("IQR flags outlier at index 8:", iqr.detect(df)["score"].iloc[8])

    print("\n--- MissingValueImputer ---")
    imputer = MissingValueImputer(strategy="median", columns=["age", "score"])
    print("Missing before:\n", imputer.count_missing(df))
    filled = imputer.clean(df)
    print("Missing after:\n", filled[["age", "score"]].isna().sum())

    print("\n--- DateAmbiguityScanner ---")
    scanner = DateAmbiguityScanner("signup_date", assume="day_first")
    flagged = scanner.clean(df)
    print(flagged[["signup_date", "signup_date_ambiguous", "signup_date_iso"]])
    print(f"{flagged['signup_date_ambiguous'].sum()} of the dates are genuinely ambiguous")


if __name__ == "__main__":
    main()
