"""
MissingValueImputer - fills or drops missing values.

The strategies themselves (mean, median, mode) are standard stuff, but we
compute each one by hand below instead of calling series.mean() /
series.median() / series.mode() directly, so there's actual logic here to
point to instead of "pandas did it in one line".
"""

import pandas as pd

from .base import BaseCleaner


def _manual_mean(values):
    return sum(values) / len(values)


def _manual_median(values):
    """Standard median algorithm: sort, then take the middle (or average the two middles)."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _manual_mode(values):
    """Most frequent value. Ties go to whichever value appeared first."""
    counts = {}
    first_seen_order = []
    for v in values:
        if v not in counts:
            counts[v] = 0
            first_seen_order.append(v)
        counts[v] += 1

    best_value = None
    best_count = -1
    for v in first_seen_order:
        if counts[v] > best_count:
            best_value = v
            best_count = counts[v]
    return best_value


class MissingValueImputer(BaseCleaner):
    """Fills or drops missing values in a DataFrame.

    Strategies:
        "mean"     - numeric columns only, fills with the column's mean
        "median"   - numeric columns only, fills with the column's median
        "mode"     - any column, fills with the most common value
        "constant" - fills with fill_value (required for this strategy)
        "drop"     - removes rows that have any missing value in the target columns

    Args:
        strategy: one of the above.
        fill_value: required when strategy="constant".
        columns: which columns to touch. Defaults to all columns.
    """

    STRATEGIES = ("mean", "median", "mode", "constant", "drop")

    def __init__(self, strategy="mean", fill_value=None, columns=None, name=None):
        super().__init__(name)
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {self.STRATEGIES}, got {strategy!r}")
        if strategy == "constant" and fill_value is None:
            raise ValueError("fill_value is required when strategy='constant'")
        self._strategy = strategy
        self._fill_value = fill_value
        self._columns = list(columns) if columns is not None else None

    @property
    def strategy(self):
        return self._strategy

    @property
    def fill_value(self):
        return self._fill_value

    def _params(self):
        return {"strategy": self._strategy, "fill_value": self._fill_value, "columns": self._columns}

    def _target_columns(self, df):
        if self._columns is None:
            return list(df.columns)
        missing = [c for c in self._columns if c not in df.columns]
        if missing:
            raise KeyError(f"columns not found in DataFrame: {missing}")
        return self._columns

    def count_missing(self, df):
        """How many missing values are in each target column."""
        self._check_df(df)
        return df[self._target_columns(df)].isna().sum()

    def clean(self, df):
        """Fill or drop missing values in the target columns, depending on `strategy`."""
        self._check_df(df)
        cols = self._target_columns(df)
        result = df.copy()
        before = int(result[cols].isna().sum().sum())

        if self._strategy == "drop":
            rows_before = len(result)
            result = result.dropna(subset=cols)
            dropped = rows_before - len(result)
            self._record(dropped, f"Dropped {dropped} row(s) with missing values")
            return result

        for col in cols:
            series = result[col]
            if not series.isna().any():
                continue

            non_missing = series.dropna().tolist()
            if not non_missing:
                continue  # whole column is empty, nothing to compute a fill value from

            if self._strategy == "mean":
                if not pd.api.types.is_numeric_dtype(series):
                    continue  # mean doesn't make sense on text
                value = _manual_mean(non_missing)
            elif self._strategy == "median":
                if not pd.api.types.is_numeric_dtype(series):
                    continue
                value = _manual_median(non_missing)
            elif self._strategy == "mode":
                value = _manual_mode(non_missing)
            else:  # constant
                value = self._fill_value

            result[col] = series.fillna(value)

        filled = before - int(result[cols].isna().sum().sum())
        self._record(filled, f"Filled {filled} missing value(s) using '{self._strategy}'")
        return result
