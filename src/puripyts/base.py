"""
The parent class every cleaner in this package is built on.

Everything that "cleans" a DataFrame (fixes dates, matches near-duplicates,
fixes encoding, whatever) extends BaseCleaner. That's what lets a
CleaningHistory run a list of totally different cleaners without caring
what each one actually does internally - it just calls .clean(df) on each
one and trusts the result.
"""

from abc import ABC, abstractmethod

import pandas as pd


class BaseCleaner(ABC):
    """Abstract parent for all cleaners.

    Subclasses only have to implement clean(df). Everything else (logging,
    naming, the repr/eq stuff) is handled here so we don't repeat it in
    every single cleaner class.

    name is just a label used in reports, e.g. so two DuplicateRemovers
    with different settings can be told apart in a printed report.
    """

    def __init__(self, name=None):
        # fall back to the class name if nobody gave us a label
        self._name = name if name is not None else self.__class__.__name__
        self._log = []
        self._rows_affected = 0

    # ---- properties (this is our encapsulation) ----

    @property
    def name(self):
        """The label for this cleaner (shows up in reports)."""
        return self._name

    @name.setter
    def name(self, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        self._name = value.strip()

    @property
    def log(self):
        """List of messages this cleaner has recorded so far. Returns a copy."""
        return list(self._log)

    @property
    def rows_affected(self):
        """How many rows/values got touched the last time clean() ran."""
        return self._rows_affected

    # ---- the method every subclass has to write ----

    @abstractmethod
    def clean(self, df):
        """Clean df and return a cleaned copy. Must not touch the original df."""

    def _params(self):
        """Settings that define this cleaner, used for __repr__ and __eq__.

        Override this in a subclass to list whatever settings it has
        (strategy, threshold, columns, etc). If you don't override it,
        repr/eq will just treat the cleaner as having no settings at all.
        """
        return {}

    # ---- small helpers subclasses can reuse ----

    @staticmethod
    def _check_df(df):
        """Raise if df isn't actually a DataFrame. Saves repeating this check everywhere."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")

    def _record(self, count, message):
        """Save what happened during a clean() call so the report can show it later."""
        self._rows_affected = int(count)
        self._log.append(message)

    # ---- dunder methods ----

    def __call__(self, df):
        """Lets you call a cleaner directly, e.g. cleaner(df) instead of cleaner.clean(df)."""
        return self.clean(df)

    def __repr__(self):
        """e.g. "CategoryNormalizer(column='status', ...)" - built from _params()."""
        args = ", ".join(f"{k}={v!r}" for k, v in self._params().items())
        return f"{self.__class__.__name__}({args})"

    def __eq__(self, other):
        """Two cleaners count as equal if same class + same settings (not same results)."""
        if not isinstance(other, BaseCleaner):
            return NotImplemented
        return type(self) is type(other) and self._params() == other._params()

    # we define __eq__ without a matching __hash__ on purpose - these objects
    # are mutable (log changes every time you run clean()), so they shouldn't
    # be used as dict keys / put in sets.
    __hash__ = None
