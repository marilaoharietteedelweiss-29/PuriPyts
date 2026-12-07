"""Cleaner for messy text values."""

import re

import pandas as pd

from .base import BaseCleaner

_SPACES = re.compile(r"\s+")


class TextNormalizer(BaseCleaner):
    """Fix spacing and letter case in text columns.

    For example, ``"  CEBU   city "`` becomes ``"Cebu City"`` with
    ``case="title"``. Non-text values (numbers, missing values) are left
    unchanged.

    Args:
        columns (list[str], optional): Text columns to clean. Defaults to
            all text columns.
        case (str or None): ``"lower"``, ``"upper"``, ``"title"``, or
            ``None`` to keep the original case. Defaults to ``"lower"``.
        name (str, optional): A label for this cleaner.

    Example:
        >>> normalizer = TextNormalizer(columns=["city"], case="title")
        >>> clean_df = normalizer.clean(df)
    """

    CASES = ("lower", "upper", "title", None)

    def __init__(self, columns=None, case="lower", name=None):
        """Create a normalizer and validate the ``case`` option (see the class docstring)."""
        super().__init__(name)
        if case not in self.CASES:
            raise ValueError(f"case must be one of {self.CASES}, got {case!r}")
        self._columns = list(columns) if columns is not None else None
        self._case = case

    @property
    def case(self):
        """str or None: The letter case applied to text."""
        return self._case

    @property
    def columns(self):
        """list[str] or None: The columns this cleaner works on."""
        return None if self._columns is None else list(self._columns)

    def _params(self):
        """Return this cleaner's settings for ``repr`` and ``==``."""
        return {"columns": self._columns, "case": self._case}

    @staticmethod
    def _is_text_column(series):
        """Check whether a column holds text.

        Args:
            series (pandas.Series): The column to check.

        Returns:
            bool: ``True`` for string or object columns.
        """
        return pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)

    def _text_columns(self, df):
        """Return the text columns to clean.

        Args:
            df (pandas.DataFrame): The data being cleaned.

        Returns:
            list[str]: Column names.

        Raises:
            KeyError: If a requested column is not in ``df``.
        """
        if self._columns is None:
            return [c for c in df.columns if self._is_text_column(df[c])]
        missing = [c for c in self._columns if c not in df.columns]
        if missing:
            raise KeyError(f"columns not found in DataFrame: {missing}")
        return self._columns

    def _normalize(self, value):
        """Clean a single value.

        Args:
            value: Any value from the column.

        Returns:
            The cleaned string, or the original value if it is not text.
        """
        if not isinstance(value, str):
            return value
        value = _SPACES.sub(" ", value).strip()
        if self._case == "lower":
            return value.lower()
        if self._case == "upper":
            return value.upper()
        if self._case == "title":
            return value.title()
        return value

    def strip_spaces(self, series):
        """Remove extra spaces from a column without changing letter case.

        Leading and trailing spaces are removed, and repeated spaces
        inside the text become a single space.

        Args:
            series (pandas.Series): A text column.

        Returns:
            pandas.Series: The column with spaces fixed.
        """
        return series.map(lambda v: _SPACES.sub(" ", v).strip() if isinstance(v, str) else v)

    def clean(self, df):
        """Normalize spacing and case in text columns.

        Args:
            df (pandas.DataFrame): The data to clean.

        Returns:
            pandas.DataFrame: A cleaned copy of ``df``.
        """
        self._check_df(df)
        result = df.copy()
        changed = 0
        for col in self._text_columns(df):
            original = result[col]
            cleaned = original.map(self._normalize)
            changed += int(((original != cleaned) & original.notna()).sum())
            result[col] = cleaned
        self._record(changed, f"Normalized {changed} text value(s)")
        return result
