"""Demo 1: each PuriPyts cleaner used on its own.

Run from the project root:  python examples/01_individual_cleaners.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from puripyts import (DuplicateRemover, MissingValueHandler,
                      OutlierHandler, TextNormalizer)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


def show(title, obj):
    """Print a titled result."""
    print(f"\n--- {title} ---")
    print(obj)


def main():
    """Show each cleaner on a small dataset."""
    df = pd.read_csv(DATA)
    show("Original data", df)

    # 1. Missing values: try every strategy
    for strategy in ("mean", "median", "mode", "drop"):
        handler = MissingValueHandler(strategy=strategy)
        out = handler.clean(df)
        show(f"MissingValueHandler('{strategy}'): {handler.log[-1]}",
             out[["name", "age", "score"]])
    const = MissingValueHandler(strategy="constant", fill_value="Unknown", columns=["city"])
    out = const.clean(df)
    show(f"MissingValueHandler('constant'): {const.log[-1]}", out[["name", "city"]])

    # 2. Duplicates: full-row vs column-based, and the keep option
    show("Duplicate rows (all columns)", DuplicateRemover().find_duplicates(df))
    for keep in ("first", "last", False):
        remover = DuplicateRemover(subset=["name"], keep=keep)
        print(f"\nDuplicateRemover(subset=['name'], keep={keep!r}) -> {len(remover.clean(df))} rows")

    # 3. Outliers: both detection methods and both actions
    for method in ("iqr", "zscore"):
        handler = OutlierHandler(method=method, columns=["score"])
        lower, upper = handler.get_bounds(df["score"])
        print(f"\nOutlierHandler('{method}'): normal range {lower:.1f} to {upper:.1f}, "
              f"outliers found = {int(handler.detect(df).values.sum())}")
    capped = OutlierHandler(method="iqr", action="cap", columns=["score"])
    out = capped.clean(df)
    show(f"OutlierHandler(action='cap'): {capped.log[-1]}", out[["name", "score"]].tail(3))

    # 4. Text: different cases
    for case in ("lower", "upper", "title", None):
        out = TextNormalizer(columns=["city"], case=case).clean(df)
        print(f"\nTextNormalizer(case={case!r}): {out['city'].dropna().unique().tolist()}")


if __name__ == "__main__":
    main()
