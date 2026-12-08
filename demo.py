"""PuriPyts demo: cleaning a small messy dataset step by step.

Run with:  python demo.py
"""

import numpy as np
import pandas as pd

import puripyts
from puripyts import (
    CleaningHistory,
    CleaningPipeline,
    DuplicateRemover,
    MissingValueHandler,
    OutlierHandler,
    TextNormalizer,
)


def make_messy_data():
    """Create a small sample dataset with common data problems."""
    return pd.DataFrame({
        "name":  ["Ana", "Ben", "Carla", "Ben", "Dino", "Ella", "Faye", "Gio", "Hana", "Ivan"],
        "city":  ["  cebu city", "Mandaue ", "CEBU CITY", "Mandaue ", "lapu-lapu",
                  "Talisay  City", np.nan, "mandaue", "Cebu   City", "LAPU-LAPU"],
        "age":   [19, 20, np.nan, 20, 21, 19, 22, np.nan, 20, 21],
        "score": [88.0, 92.5, 79.0, 92.5, 85.0, np.nan, 90.0, 87.5, 999.0, 84.0],
    })


def section(title):
    """Print a section heading."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    """Run the demo."""
    print(f"PuriPyts version {puripyts.__version__}")
    df = make_messy_data()

    section("1. Messy data")
    print(df)

    section("2. Using each cleaner on its own")
    missing = MissingValueHandler(strategy="median")
    print("Missing values per column:")
    print(missing.count_missing(df))
    print(missing.clean(df)[["name", "age", "score"]])
    print("->", missing.log[-1])

    dupes = DuplicateRemover(subset=["name", "city"])
    print("\nDuplicate rows found:")
    print(dupes.find_duplicates(df))

    outliers = OutlierHandler(method="iqr", action="remove")
    lower, upper = outliers.get_bounds(df["score"])
    print(f"\nNormal score range (IQR): {lower:.2f} to {upper:.2f}")
    print("Outliers found:", int(outliers.detect(df).values.sum()))

    text = TextNormalizer(columns=["city"], case="title")
    print("\nCity before / after:")
    print(pd.DataFrame({"before": df["city"], "after": text.clean(df)["city"]}))

    section("3. Full cleaning pipeline")
    pipeline = CleaningPipeline()
    pipeline.add(TextNormalizer(columns=["city"], case="title"))
    pipeline.add(DuplicateRemover(subset=["name", "city"]))
    pipeline.add(OutlierHandler(method="iqr", action="remove"))
    pipeline.add(MissingValueHandler(strategy="median"))
    clean_df = pipeline.run(df)
    print(clean_df)
    print()
    print(pipeline.report)

    section("4. OOP features")
    print("repr:            ", repr(pipeline[0]))
    print("len(pipeline):   ", len(pipeline))
    bigger = pipeline + MissingValueHandler(strategy="mode")
    print("pipeline + x:    ", f"{len(bigger)} cleaners (original still has {len(pipeline)})")
    print("== (same setup): ", DuplicateRemover() == DuplicateRemover())
    print("== (different):  ", DuplicateRemover() == DuplicateRemover(keep="last"))
    print("call as function:", len(DuplicateRemover()(df)), "rows")
    print("protected attr:  ", "strategy =", missing.strategy, "(read-only property)")
    print("inheritance:     ", isinstance(missing, puripyts.BaseCleaner))

    section("5. CleaningHistory: undo, replay, and diff")
    history = CleaningHistory()
    history.apply(TextNormalizer(columns=["city"], case="title"), df)
    history.apply(DuplicateRemover(subset=["name", "city"]))
    history.apply(MissingValueHandler(strategy="median"))
    print(f"steps applied:   {len(history)}")
    for step in history:
        print("  -", step)

    restored = history.undo_last()
    print(f"after undo_last(): {len(history)} step(s) left, {len(restored)} rows")

    replayed = history.replay(df.copy())
    print("replay() on a copy matches the original run:", replayed == history)
    print("inheritance:     ", isinstance(history, CleaningPipeline))


if __name__ == "__main__":
    main()
