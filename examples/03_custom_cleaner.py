"""Demo 3: extending PuriPyts with your own cleaner (inheritance + polymorphism).

Any class that inherits from BaseCleaner and overrides clean() can be used
in a CleaningPipeline, with no changes to the pipeline itself.

Run from the project root:  python examples/03_custom_cleaner.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from puripyts import BaseCleaner, CleaningPipeline, TextNormalizer

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample_messy.csv")


class ColumnDropper(BaseCleaner):
    """Remove columns that are not needed.

    Args:
        columns (list[str]): Names of the columns to remove.
    """

    def __init__(self, columns, name=None):
        """Store the columns to remove."""
        super().__init__(name)
        self._columns = list(columns)

    def _params(self):
        """Return settings for repr and ==."""
        return {"columns": self._columns}

    def clean(self, df):
        """Return a copy of ``df`` without the chosen columns."""
        self._check_df(df)
        present = [c for c in self._columns if c in df.columns]
        self._record(len(present), f"Dropped {len(present)} column(s): {present}")
        return df.drop(columns=present)


def main():
    """Use the custom cleaner on its own and inside a pipeline."""
    df = pd.read_csv(DATA)

    dropper = ColumnDropper(["age"])
    print(repr(dropper))
    print("isinstance(dropper, BaseCleaner):", isinstance(dropper, BaseCleaner))
    print("columns after:", list(dropper(df).columns))

    pipeline = CleaningPipeline([dropper, TextNormalizer(columns=["city"], case="upper")])
    result = pipeline.run(df)
    print("\n" + str(pipeline.report))
    print(result.head(3))


if __name__ == "__main__":
    main()
