"""Demo 4: how PuriPyts reports mistakes (input validation).

Run from the project root:  python examples/04_error_handling.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from puripyts import (BaseCleaner, CleaningPipeline, DuplicateRemover,
                      MissingValueHandler, OutlierHandler, TextNormalizer)


def attempt(label, func):
    """Run ``func`` and print the error it raises."""
    try:
        func()
    except Exception as error:  # demo only: show every kind of error
        print(f"{label:<42} -> {type(error).__name__}: {error}")
    else:
        print(f"{label:<42} -> no error")


def main():
    """Trigger each validation error on purpose."""
    df = pd.DataFrame({"a": [1, 2, 3], "label": ["x", "y", "z"]})

    attempt("MissingValueHandler(strategy='average')", lambda: MissingValueHandler("average"))
    attempt("MissingValueHandler('constant') no value", lambda: MissingValueHandler("constant"))
    attempt("DuplicateRemover(keep='middle')", lambda: DuplicateRemover(keep="middle"))
    attempt("OutlierHandler(threshold=-1)", lambda: OutlierHandler(threshold=-1))
    attempt("OutlierHandler(columns=['label'])", lambda: OutlierHandler(columns=["label"]).clean(df))
    attempt("TextNormalizer(case='camel')", lambda: TextNormalizer(case="camel"))
    attempt("TextNormalizer(columns=['zzz'])", lambda: TextNormalizer(columns=["zzz"]).clean(df))
    attempt("clean() with a list instead of DataFrame", lambda: DuplicateRemover().clean([1, 2]))
    attempt("CleaningPipeline().add('text')", lambda: CleaningPipeline().add("text"))
    attempt("BaseCleaner() (abstract)", lambda: BaseCleaner())
    attempt("cleaner.name = ''", lambda: setattr(DuplicateRemover(), "name", ""))


if __name__ == "__main__":
    main()
