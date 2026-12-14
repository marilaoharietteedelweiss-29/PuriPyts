"""PuriPyts demo - a quick tour of everything the library can do.

For a closer look at any one piece, check examples/01 through examples/05.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd

from puripyts import (CategoryNormalizer, CleaningHistory, CleaningPipeline,
                      DateAmbiguityScanner, IQROutlierDetector, MarkupStripper,
                      MissingValueImputer, MojibakeFixer, NearDuplicateDetector,
                      ZScoreOutlierDetector)


def section(title):
    """Little helper so the output isn't just a wall of text."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    """Run through structured cleaning, pipelines, history, and text cleaning."""
    df = pd.read_csv("data/sample_messy.csv", keep_default_na=False, na_values=[""])

    section("1. The raw, messy data")
    print(df)

    section("2. Structured cleaners, run one at a time")
    dedup = NearDuplicateDetector(subset=["name"], threshold=0.85)
    after_dedup = dedup.clean(df)
    print(f"NearDuplicateDetector: {len(df)} rows -> {len(after_dedup)} rows")

    normalizer = CategoryNormalizer("status")
    after_status = normalizer.clean(after_dedup)
    print(f"CategoryNormalizer mapped: {normalizer.mapping}")

    outliers = ZScoreOutlierDetector(columns=["score"])
    print(f"ZScoreOutlierDetector flags: {outliers.detect(after_status)['score'].sum()} row(s)")

    section("3. CleaningPipeline - chain several cleaners, get one report")
    pipeline = CleaningPipeline([
        NearDuplicateDetector(subset=["name"], threshold=0.85),
        IQROutlierDetector(columns=["score"]),
        MissingValueImputer(strategy="median", columns=["age", "score"]),
    ])
    clean_df = pipeline.run(df)
    print(pipeline.report)

    section("4. CleaningHistory - the same pipeline, but undoable")
    history = CleaningHistory()
    history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), df)
    history.apply(MissingValueImputer(strategy="median", columns=["age", "score"]))
    print(f"{len(history)} step(s) applied")
    history.undo_last()
    print(f"after undo_last(): {len(history)} step(s), {len(history.current)} rows")

    section("5. Unstructured text cleaning")
    messy_text = "cafÃ© was lovely, <b>would</b> go again &amp; again"
    text_df = pd.DataFrame({"review": [messy_text]})
    fixed = MojibakeFixer().clean(text_df)
    fixed = MarkupStripper().clean(fixed)
    print(f"'{messy_text}'\n  -> '{fixed['review'].iloc[0]}'")

    section("6. Date ambiguity")
    dates = DateAmbiguityScanner("signup_date", assume="day_first")
    flagged = dates.clean(df)
    n_ambiguous = flagged["signup_date_ambiguous"].sum()
    print(f"{n_ambiguous} of {len(df)} dates can't be resolved without guessing")

    section("Done")


if __name__ == "__main__":
    main()
