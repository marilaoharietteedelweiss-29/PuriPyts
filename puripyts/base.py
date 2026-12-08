"""Base class shared by every PuriPyts cleaner."""

from abc import ABC, abstractmethod

import pandas as pd


class BaseCleaner(ABC):
    """Abstract parent class for all cleaners in PuriPyts.

    Every cleaner inherits from this class and overrides :meth:`clean`.
    Because they all share the same interface, a :class:`CleaningPipeline`
    can run any mix of cleaners without knowing their exact type.

    Attributes are protected (prefixed with ``_``) and are read through
    properties, so outside code cannot accidentally change a cleaner's
    internal state.

    Args:
        name (str, optional): A label for this cleaner. Defaults to the
            class name, for example ``"DuplicateRemover"``.
    """

    def __init__(self, name=None):
        """Create the cleaner with an optional label (see the class docstring)."""
        self._name = name if name is not None else self.__class__.__name__
        self._log = []
        self._rows_affected = 0

    # ------------------------------------------------------------------
    # Properties (encapsulation)
    # ------------------------------------------------------------------
    @property
    def name(self):
        """str: The cleaner's label."""
        return self._name

    @name.setter
    def name(self, value):
        """Set a new label for the cleaner.

        Args:
            value (str): The new name. Must be a non-empty string.

        Raises:
            ValueError: If ``value`` is not a non-empty string.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        self._name = value.strip()

    @property
    def log(self):
        """list[str]: A copy of the messages recorded by this cleaner."""
        return list(self._log)

    @property
    def rows_affected(self):
        """int: Number of rows or values changed by the last :meth:`clean` call."""
        return self._rows_affected

    # ------------------------------------------------------------------
    # Methods subclasses must provide (polymorphism)
    # ------------------------------------------------------------------
    @abstractmethod
    def clean(self, df):
        """Clean a DataFrame and return the cleaned copy.

        Subclasses override this method with their own cleaning logic.
        The original DataFrame is never modified.

        Args:
            df (pandas.DataFrame): The data to clean.

        Returns:
            pandas.DataFrame: A cleaned copy of ``df``.
        """

    def _params(self):
        """Return the settings that define this cleaner.

        Subclasses override this so that :meth:`__repr__` and
        :meth:`__eq__` reflect their own settings.

        Returns:
            dict: Setting names mapped to their values.
        """
        return {}

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------
    @staticmethod
    def _check_df(df):
        """Make sure the input is a pandas DataFrame.

        Args:
            df: The object to check.

        Raises:
            TypeError: If ``df`` is not a pandas DataFrame.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"expected a pandas DataFrame, got {type(df).__name__}"
            )

    def _record(self, count, message):
        """Save the result of a cleaning run.

        Args:
            count (int): Number of rows or values changed.
            message (str): A short description of what was done.
        """
        self._rows_affected = int(count)
        self._log.append(message)

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------
    def __call__(self, df):
        """Allow a cleaner to be used like a function: ``cleaner(df)``.

        Args:
            df (pandas.DataFrame): The data to clean.

        Returns:
            pandas.DataFrame: The result of :meth:`clean`.
        """
        return self.clean(df)

    def __repr__(self):
        """Return a readable representation, e.g. ``DuplicateRemover(keep='first')``."""
        args = ", ".join(f"{k}={v!r}" for k, v in self._params().items())
        return f"{self.__class__.__name__}({args})"

    def __eq__(self, other):
        """Two cleaners are equal if they are the same type with the same settings.

        Args:
            other: The object to compare with.

        Returns:
            bool: ``True`` if both cleaners would clean data the same way.
        """
        if not isinstance(other, BaseCleaner):
            return NotImplemented
        return type(self) is type(other) and self._params() == other._params()

    __hash__ = None
