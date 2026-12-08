"""Cleaner for outliers (extreme values) in numeric columns."""

import pandas as pd

from .base import BaseCleaner


class OutlierHandler(BaseCleaner):
    """Detect outliers in numeric columns and remove or cap them.

    Methods:
        * ``"iqr"``: a value is an outlier if it is below
          ``Q1 - threshold * IQR`` or above ``Q3 + threshold * IQR``.
          Default threshold is 1.5.
        * ``"zscore"``: a value is an outlier if it is more than
          ``threshold`` standard deviations from the mean.
          Default threshold is 3.0.

    Actions:
        * ``"remove"``: drop rows that contain an outlier.
        * ``"cap"``: replace outliers with the nearest allowed limit.

    Args:
        method (str): ``"iqr"`` or ``"zscore"``. Defaults to ``"iqr"``.
        threshold (float, optional): How strict detection is. Uses the
            method's default if not given.
        action (str): ``"remove"`` or ``"cap"``. Defaults to ``"remove"``.
        columns (list[str], optional): Numeric columns to check.
            Defaults to all numeric columns.
        name (str, optional): A label for this cleaner.

    Example:
        >>> handler = OutlierHandler(method="zscore", action="cap")
        >>> clean_df = handler.clean(df)
    """

    METHODS = {"iqr": 1.5, "zscore": 3.0}
    ACTIONS = ("remove", "cap")

    def __init__(self, method="iqr", threshold=None, action="remove",
                 columns=None, name=None):
        """Create a handler and validate the method, action and threshold (see the class docstring)."""
        super().__init__(name)
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {tuple(self.METHODS)}, got {method!r}")
        if action not in self.ACTIONS:
            raise ValueError(f"action must be one of {self.ACTIONS}, got {action!r}")
        if threshold is not None and threshold <= 0:
            raise ValueError("threshold must be a positive number")
        self._method = method
        self._threshold = float(threshold) if threshold is not None else self.METHODS[method]
        self._action = action
        self._columns = list(columns) if columns is not None else None

    @property
    def method(self):
        """str: The detection method, ``"iqr"`` or ``"zscore"``."""
        return self._method

    @property
    def threshold(self):
        """float: How far from normal a value must be to count as an outlier."""
        return self._threshold

    @property
    def action(self):
        """str: What happens to outliers, ``"remove"`` or ``"cap"``."""
        return self._action

    def _params(self):
        """Return this cleaner's settings for ``repr`` and ``==``."""
        return {
            "method": self._method,
            "threshold": self._threshold,
            "action": self._action,
            "columns": self._columns,
        }

    def _numeric_columns(self, df):
        """Return the numeric columns to check.

        Args:
            df (pandas.DataFrame): The data being cleaned.

        Returns:
            list[str]: Numeric column names.

        Raises:
            KeyError: If a requested column is not in ``df``.
            TypeError: If a requested column is not numeric.
        """
        if self._columns is None:
            return list(df.select_dtypes(include="number").columns)
        for col in self._columns:
            if col not in df.columns:
                raise KeyError(f"column not found in DataFrame: {col!r}")
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise TypeError(f"column {col!r} is not numeric")
        return self._columns

    def get_bounds(self, series):
        """Calculate the lower and upper limits for normal values.

        Args:
            series (pandas.Series): A numeric column.

        Returns:
            tuple[float, float]: ``(lower, upper)`` limits.
        """
        values = series.dropna()
        if self._method == "iqr":
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            spread = q3 - q1
            return q1 - self._threshold * spread, q3 + self._threshold * spread
        mean, std = values.mean(), values.std()
        if pd.isna(std) or std == 0:
            return mean, mean  # every value is the same, so nothing is extreme
        return mean - self._threshold * std, mean + self._threshold * std

    def detect(self, df):
        """Mark which values are outliers.

        Args:
            df (pandas.DataFrame): The data to inspect.

        Returns:
            pandas.DataFrame: ``True`` where a value is an outlier, for each
            numeric column checked.
        """
        self._check_df(df)
        mask = pd.DataFrame(False, index=df.index, columns=self._numeric_columns(df))
        for col in mask.columns:
            lower, upper = self.get_bounds(df[col])
            if lower == upper:
                continue
            mask[col] = (df[col] < lower) | (df[col] > upper)
        return mask

    def clean(self, df):
        """Remove or cap outliers.

        Args:
            df (pandas.DataFrame): The data to clean.

        Returns:
            pandas.DataFrame: A cleaned copy of ``df``.
        """
        self._check_df(df)
        mask = self.detect(df)
        result = df.copy()

        if self._action == "remove":
            rows = mask.any(axis=1)
            result = result[~rows]
            count = int(rows.sum())
            self._record(count, f"Removed {count} row(s) with outliers ({self._method})")
            return result

        for col in mask.columns:
            if mask[col].any():
                lower, upper = self.get_bounds(df[col])
                result[col] = result[col].clip(lower=lower, upper=upper)
        count = int(mask.values.sum())
        self._record(count, f"Capped {count} outlier value(s) ({self._method})")
        return result
