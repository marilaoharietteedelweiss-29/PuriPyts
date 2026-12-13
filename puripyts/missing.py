"""Cleaner for missing (empty) values."""

import pandas as pd

from .base import BaseCleaner


class MissingValueHandler(BaseCleaner):
    """Fill or drop missing values in a DataFrame.

    Strategies:
        * ``"mean"``: fill numeric columns with the column mean.
        * ``"median"``: fill numeric columns with the column median.
        * ``"mode"``: fill any column with its most common value.
        * ``"constant"``: fill with ``fill_value``.
        * ``"drop"``: remove rows that have missing values.

    Args:
        strategy (str): One of the strategies above. Defaults to ``"mean"``.
        fill_value (optional): The value used when ``strategy="constant"``.
        columns (list[str], optional): Columns to clean. Defaults to all columns.
        name (str, optional): A label for this cleaner.

    Example:
        >>> handler = MissingValueHandler(strategy="median")
        >>> clean_df = handler.clean(df)
    """

    STRATEGIES = ("mean", "median", "mode", "constant", "drop")

    def __init__(self, strategy="mean", fill_value=None, columns=None, name=None):
        """Create a handler and validate the chosen strategy (see the class docstring)."""
        super().__init__(name)
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"strategy must be one of {self.STRATEGIES}, got {strategy!r}"
            )
        if strategy == "constant" and fill_value is None:
            raise ValueError("fill_value is required when strategy='constant'")
        self._strategy = strategy
        self._fill_value = fill_value
        self._columns = list(columns) if columns is not None else None

    @property
    def strategy(self):
        """str: The strategy used to handle missing values."""
        return self._strategy

    @property
    def fill_value(self):
        """The value used by the ``"constant"`` strategy."""
        return self._fill_value

    def _params(self):
        """Return this cleaner's settings for ``repr`` and ``==``."""
        return {
            "strategy": self._strategy,
            "fill_value": self._fill_value,
            "columns": self._columns,
        }

    def _target_columns(self, df):
        """Return the columns this cleaner should work on.

        Args:
            df (pandas.DataFrame): The data being cleaned.

        Returns:
            list[str]: Column names that exist in ``df``.

        Raises:
            KeyError: If a requested column is not in ``df``.
        """
        if self._columns is None:
            return list(df.columns)
        missing = [c for c in self._columns if c not in df.columns]
        if missing:
            raise KeyError(f"columns not found in DataFrame: {missing}")
        return self._columns

    def count_missing(self, df):
        """Count missing values in each column.

        Args:
            df (pandas.DataFrame): The data to inspect.

        Returns:
            pandas.Series: Number of missing values per column.
        """
        self._check_df(df)
        return df[self._target_columns(df)].isna().sum()

    def clean(self, df):
        """Fill or drop missing values according to the chosen strategy.

        Args:
            df (pandas.DataFrame): The data to clean.

        Returns:
            pandas.DataFrame: A cleaned copy of ``df``.
        """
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
            if self._strategy in ("mean", "median"):
                if not pd.api.types.is_numeric_dtype(series):
                    continue  # mean/median only make sense for numbers
                value = series.mean() if self._strategy == "mean" else series.median()
            elif self._strategy == "mode":
                modes = series.mode(dropna=True)
                if modes.empty:
                    continue  # column is entirely empty
                value = modes.iloc[0]
            else:  # constant
                value = self._fill_value
            result[col] = series.fillna(value)

        filled = before - int(result[cols].isna().sum().sum())
        self._record(filled, f"Filled {filled} missing value(s) using '{self._strategy}'")
        return result
