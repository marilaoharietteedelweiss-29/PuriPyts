"""Cleaner for duplicate rows."""

from .base import BaseCleaner


class DuplicateRemover(BaseCleaner):
    """Remove repeated rows from a DataFrame.

    Args:
        subset (list[str], optional): Only compare these columns when
            looking for duplicates. Defaults to all columns.
        keep (str or bool): Which copy to keep: ``"first"``, ``"last"``,
            or ``False`` to remove every copy. Defaults to ``"first"``.
        name (str, optional): A label for this cleaner.

    Example:
        >>> remover = DuplicateRemover(subset=["id"])
        >>> clean_df = remover.clean(df)
    """

    KEEP_OPTIONS = ("first", "last", False)

    def __init__(self, subset=None, keep="first", name=None):
        """Create a remover and validate the ``keep`` option (see the class docstring)."""
        super().__init__(name)
        if keep not in self.KEEP_OPTIONS:
            raise ValueError(f"keep must be one of {self.KEEP_OPTIONS}, got {keep!r}")
        self._subset = list(subset) if subset is not None else None
        self._keep = keep

    @property
    def subset(self):
        """list[str] or None: Columns compared when finding duplicates."""
        return None if self._subset is None else list(self._subset)

    @property
    def keep(self):
        """str or bool: Which copy of a duplicate is kept."""
        return self._keep

    def _params(self):
        """Return this cleaner's settings for ``repr`` and ``==``."""
        return {"subset": self._subset, "keep": self._keep}

    def find_duplicates(self, df):
        """Show every row that has a duplicate, without removing anything.

        Args:
            df (pandas.DataFrame): The data to inspect.

        Returns:
            pandas.DataFrame: All rows that appear more than once.
        """
        self._check_df(df)
        return df[df.duplicated(subset=self._subset, keep=False)]

    def clean(self, df):
        """Remove duplicate rows.

        Args:
            df (pandas.DataFrame): The data to clean.

        Returns:
            pandas.DataFrame: A copy of ``df`` without duplicate rows.
        """
        self._check_df(df)
        result = df.drop_duplicates(subset=self._subset, keep=self._keep)
        removed = len(df) - len(result)
        self._record(removed, f"Removed {removed} duplicate row(s)")
        return result.copy()
