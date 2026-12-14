"""Demo 5: writing your own cleaner by inheriting from BaseCleaner.

Run from the project root:  python examples/05_custom_cleaner.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from puripyts import BaseCleaner, CleaningPipeline, NearDuplicateDetector


class ColumnDropper(BaseCleaner):
    """A tiny custom cleaner that just drops a list of columns.

    This is here to show that you don't have to use any of the built-in
    cleaners - anything that extends BaseCleaner and implements clean()
    will work in a CleaningPipeline / CleaningHistory without changing
    anything else.
    """

    def __init__(self, columns, name=None):
        super().__init__(name)
        self._columns = list(columns)

    def _params(self):
        """Settings shown in repr()/used by ==."""
        return {"columns": self._columns}

    def clean(self, df):
        """Drop the configured columns and return what's left."""
        self._check_df(df)
        existing = [c for c in self._columns if c in df.columns]
        self._record(len(existing), f"Dropped columns {existing}")
        return df.drop(columns=existing)


def main():
    """Use the custom cleaner right alongside a built-in one."""
    df = pd.DataFrame({
        "name": ["Ana", "ana", "Ben"],
        "internal_notes": ["x", "y", "z"],
    })
    print("Before:", list(df.columns))

    pipeline = CleaningPipeline([
        ColumnDropper(["internal_notes"]),
        NearDuplicateDetector(subset=["name"], threshold=0.85),
    ])
    out = pipeline.run(df)
    print("After:", list(out.columns), "-", len(out), "row(s)")
    print(pipeline.report)


if __name__ == "__main__":
    main()
