"""
Outlier detection - two different strategies (IQR and Z-score) sharing one
parent class.

The actual detection math (percentiles, mean, standard deviation) is done
by hand here instead of just calling df.quantile()/.mean()/.std(), per the
whole point of this rewrite - we want to be able to explain exactly how
the numbers come out, not just "pandas did it".
"""

import math
from abc import abstractmethod

import pandas as pd

from .base import BaseCleaner


def _percentile(sorted_values, p):
    """The percentile of a value using linear interpolation between ranks.

    sorted_values must already be sorted ascending. p is between 0 and 1
    (0.25 for Q1, 0.75 for Q3, etc).

    This is the same "linear interpolation" method numpy/pandas use by
    default, just written out so it's visible what's actually happening:
    find the fractional rank the percentile lands on, then blend the two
    values on either side of it.
    """
    n = len(sorted_values)
    if n == 0:
        raise ValueError("can't take a percentile of an empty series")
    if n == 1:
        return sorted_values[0]

    rank = p * (n - 1)
    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)
    if lower_index == upper_index:
        return sorted_values[lower_index]

    # how far rank sits between the two indices, 0..1
    fraction = rank - lower_index
    return sorted_values[lower_index] + fraction * (sorted_values[upper_index] - sorted_values[lower_index])


def _mean(values):
    return sum(values) / len(values)


def _std(values):
    """Population-ish standard deviation (we use n, not n-1 - fine for this use case)."""
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / len(values)
    return math.sqrt(variance)


class OutlierDetector(BaseCleaner):
    """Shared logic for finding and handling outliers in numeric columns.

    Don't use this class directly - use IQROutlierDetector or
    ZScoreOutlierDetector. They just need to say how to compute the
    (lower, upper) bounds for "normal" values; everything else (which
    columns to check, whether to remove or cap, bookkeeping) lives here.

    Args:
        action: "remove" drops rows with an outlier, "cap" clips outlier
            values to the nearest bound instead of dropping the row.
        columns: numeric columns to check. Defaults to every numeric column.
    """

    def __init__(self, action="remove", columns=None, name=None):
        super().__init__(name)
        if action not in ("remove", "cap"):
            raise ValueError(f"action must be 'remove' or 'cap', got {action!r}")
        self._action = action
        self._columns = list(columns) if columns is not None else None

    @property
    def action(self):
        return self._action

    @property
    def columns(self):
        return None if self._columns is None else list(self._columns)

    def _numeric_columns(self, df):
        if self._columns is not None:
            for col in self._columns:
                if col not in df.columns:
                    raise KeyError(f"column not found in DataFrame: {col!r}")
                if not pd.api.types.is_numeric_dtype(df[col]):
                    raise TypeError(f"column {col!r} is not numeric")
            return self._columns
        return list(df.select_dtypes(include="number").columns)

    @abstractmethod
    def _bounds(self, values):
        """Return (lower, upper) bounds given a list of non-missing numeric values.

        Each subclass implements its own version of this - that's the
        polymorphism here, the parent class calls this without knowing
        which formula is actually being used underneath.
        """

    def get_bounds(self, series):
        """Public wrapper around _bounds() that handles pulling out the clean values first."""
        values = sorted(v for v in series.dropna().tolist())
        if not values:
            return float("nan"), float("nan")
        return self._bounds(values)

    def detect(self, df):
        """Boolean DataFrame: True wherever a value is flagged as an outlier."""
        self._check_df(df)
        columns = self._numeric_columns(df)
        mask = pd.DataFrame(False, index=df.index, columns=columns)
        for col in columns:
            lower, upper = self.get_bounds(df[col])
            if lower == upper:
                continue  # every value is identical, nothing can be "extreme"
            mask[col] = (df[col] < lower) | (df[col] > upper)
        return mask

    def clean(self, df):
        """Remove or cap whatever detect() flagged, depending on `action`."""
        self._check_df(df)
        mask = self.detect(df)
        result = df.copy()

        if self._action == "remove":
            flagged_rows = mask.any(axis=1)
            result = result[~flagged_rows]
            count = int(flagged_rows.sum())
            self._record(count, f"Removed {count} row(s) with outliers")
            return result

        for col in mask.columns:
            if mask[col].any():
                lower, upper = self.get_bounds(df[col])
                result[col] = result[col].clip(lower=lower, upper=upper)
        count = int(mask.to_numpy().sum())
        self._record(count, f"Capped {count} outlier value(s)")
        return result


class IQROutlierDetector(OutlierDetector):
    """Flags values outside Q1 - k*IQR .. Q3 + k*IQR (the classic Tukey fence).

    k defaults to 1.5, which is the usual rule-of-thumb value.
    """

    def __init__(self, threshold=1.5, action="remove", columns=None, name=None):
        super().__init__(action, columns, name)
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self._threshold = float(threshold)

    @property
    def threshold(self):
        return self._threshold

    def _params(self):
        return {"threshold": self._threshold, "action": self._action, "columns": self._columns}

    def _bounds(self, values):
        q1 = _percentile(values, 0.25)
        q3 = _percentile(values, 0.75)
        iqr = q3 - q1
        return q1 - self._threshold * iqr, q3 + self._threshold * iqr


class ZScoreOutlierDetector(OutlierDetector):
    """Flags values more than k standard deviations from the mean.

    k defaults to 3.0. Works best when the column is roughly
    bell-curve-shaped - IQROutlierDetector is the safer default for
    skewed data.
    """

    def __init__(self, threshold=3.0, action="remove", columns=None, name=None):
        super().__init__(action, columns, name)
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self._threshold = float(threshold)

    @property
    def threshold(self):
        return self._threshold

    def _params(self):
        return {"threshold": self._threshold, "action": self._action, "columns": self._columns}

    def _bounds(self, values):
        mean = _mean(values)
        std = _std(values)
        if std == 0:
            return mean, mean  # no spread at all, so nothing counts as an outlier
        return mean - self._threshold * std, mean + self._threshold * std
