"""Reversible, auditable cleaning history.

A :class:`CleaningPipeline` cleans a DataFrame and reports what happened, but
once it is done, every intermediate state is gone — there is no way to undo
the last step, replay the same steps on a new file next month, or check
whether two cleaning runs did the same thing. :class:`CleaningHistory` adds
exactly that on top of the existing pipeline, by remembering a snapshot
before every step.
"""

from .base import BaseCleaner
from .pipeline import CleaningPipeline


class CleaningStep:
    """One cleaner's run, remembered well enough to undo or inspect later.

    A :class:`CleaningHistory` creates one ``CleaningStep`` each time it
    applies a cleaner. The step does not clean anything itself — the
    cleaner already did that — it simply keeps a snapshot of the data from
    right before the cleaner ran, plus a frozen copy of what the cleaner
    reported, so that information is still correct even if the same
    cleaner instance is later reused (for example during :meth:`CleaningHistory.replay`).

    Args:
        cleaner (BaseCleaner): The cleaner that was run.
        before (pandas.DataFrame): A snapshot of the data before the cleaner ran.
        rows_before (int): Row count before the cleaner ran.
        rows_after (int): Row count after the cleaner ran.
    """

    def __init__(self, cleaner, before, rows_before, rows_after):
        """Record a completed step (see the class docstring)."""
        self._cleaner = cleaner
        self._before = before
        self._rows_before = int(rows_before)
        self._rows_after = int(rows_after)
        self._rows_affected = cleaner.rows_affected
        log = cleaner.log
        self._message = log[-1] if log else ""

    @property
    def cleaner(self):
        """BaseCleaner: The cleaner that was run for this step."""
        return self._cleaner

    @property
    def rows_before(self):
        """int: Row count before this step ran."""
        return self._rows_before

    @property
    def rows_after(self):
        """int: Row count after this step ran."""
        return self._rows_after

    @property
    def rows_affected(self):
        """int: Rows or values changed by this step."""
        return self._rows_affected

    @property
    def message(self):
        """str: A short description of what this step did."""
        return self._message

    def undo(self):
        """Return the data as it was right before this step ran.

        Returns:
            pandas.DataFrame: A fresh copy of the pre-step snapshot, so the
            stored snapshot itself is never modified by the caller.
        """
        return self._before.copy()

    def __repr__(self):
        """Return a readable one-liner, e.g. ``DuplicateRemover(...) -> Removed 1 duplicate row(s)``."""
        if self._message:
            return f"{self._cleaner!r} -> {self._message}"
        return repr(self._cleaner)

    def __eq__(self, other):
        """Two steps are equal if the same kind of cleaner, with the same settings, was run.

        This compares the cleaner's type and settings (via
        :meth:`BaseCleaner.__eq__`), not the exact rows it produced — two
        steps are considered the same step if they *would* clean data the
        same way, which is what :meth:`CleaningHistory.diff` relies on.

        Args:
            other: The object to compare with.

        Returns:
            bool: ``True`` if both steps ran the same kind of cleaner.
        """
        if not isinstance(other, CleaningStep):
            return NotImplemented
        return self._cleaner == other._cleaner

    __hash__ = None


class CleaningHistory(CleaningPipeline):
    """A :class:`CleaningPipeline` that remembers every step it has run.

    Where :meth:`CleaningPipeline.run` cleans a DataFrame in one pass and
    discards each intermediate state, ``CleaningHistory`` keeps one
    :class:`CleaningStep` per cleaner applied — snapshot included — so a run
    can be stepped backward to any earlier point (:meth:`undo_last`,
    :meth:`undo_to`), replayed on a different DataFrame (:meth:`replay`), or
    compared against another history (:meth:`diff`).

    Because it inherits from :class:`CleaningPipeline`, anything that
    already works with a pipeline — ``add``, ``+``, ``len``, iterating over
    its cleaners — still works the same way on a history.

    Example:
        >>> history = CleaningHistory()
        >>> clean_df = history.apply(DuplicateRemover(), df)
        >>> clean_df = history.apply(MissingValueHandler(strategy="median"))
        >>> len(history)                     # 2
        >>> history[1]                       # MissingValueHandler(...) -> Filled 3 missing value(s) ...
        >>> clean_df = history.undo_last()   # back to right after DuplicateRemover
        >>> replayed = history.replay(new_df)  # re-run both steps on new_df
    """

    def __init__(self, cleaners=None):
        """Create an empty history, optionally starting with a list of cleaners to apply later."""
        super().__init__(cleaners)
        self._steps = []
        self._current = None

    @property
    def steps(self):
        """list[CleaningStep]: A copy of the steps applied so far."""
        return list(self._steps)

    @property
    def current(self):
        """pandas.DataFrame or None: The data after every applied step so far."""
        return self._current

    def apply(self, cleaner, df=None):
        """Run one cleaner and record a step that can later be undone.

        Args:
            cleaner (BaseCleaner): The cleaner to run.
            df (pandas.DataFrame, optional): The data to start from. Required
                the first time ``apply`` is called; later calls default to
                :attr:`current`, the result of the previous step.

        Returns:
            pandas.DataFrame: The data after this cleaner ran.

        Raises:
            ValueError: If no data has been supplied yet.
        """
        if df is not None:
            BaseCleaner._check_df(df)
            self._current = df
        if self._current is None:
            raise ValueError("apply() needs a DataFrame the first time it is called")

        self.add(cleaner)
        before_snapshot = self._current.copy()
        rows_before = len(self._current)
        self._current = cleaner.clean(self._current)
        step = CleaningStep(cleaner, before_snapshot, rows_before, len(self._current))
        self._steps.append(step)
        self._report.record(
            cleaner.name, rows_before, len(self._current),
            changes=step.rows_affected, details=step.message,
        )
        return self._current

    def run(self, df):
        """Apply every cleaner already added to the history, in order, keeping steps.

        This lets a history be built with :meth:`add` (like a plain
        :class:`CleaningPipeline`) and then run all at once, the same way
        :meth:`CleaningPipeline.run` does, but with full undo/replay support
        available afterwards.

        Args:
            df (pandas.DataFrame): The data to clean. It is not modified.

        Returns:
            pandas.DataFrame: The fully cleaned data.
        """
        BaseCleaner._check_df(df)
        self._steps = []
        self._report.clear()
        self._current = df
        cleaners, self._cleaners = self._cleaners, []
        for cleaner in cleaners:
            self.apply(cleaner)
        return self._current

    def undo_last(self):
        """Undo the most recently applied step.

        Returns:
            pandas.DataFrame: The data as it was right before the undone step ran.

        Raises:
            IndexError: If there are no steps to undo.
        """
        if not self._steps:
            raise IndexError("no steps to undo")
        self._cleaners.pop()
        step = self._steps.pop()
        self._current = step.undo()
        self._rebuild_report()
        return self._current

    def undo_to(self, step_index):
        """Undo back through every step after a given point.

        Args:
            step_index (int): How many steps to keep. After this call the
                history has exactly ``step_index`` steps left, and the data
                is back to how it was right before step ``step_index`` ran.
                Use ``0`` to undo everything.

        Returns:
            pandas.DataFrame: The data at that point in the history.

        Raises:
            ValueError: If ``step_index`` is negative or larger than the
                number of steps applied so far.
        """
        if step_index < 0 or step_index > len(self._steps):
            raise ValueError(
                f"step_index must be between 0 and {len(self._steps)}, got {step_index}"
            )
        while len(self._steps) > step_index:
            self.undo_last()
        return self._current

    def replay(self, df):
        """Apply the same sequence of cleaners, in the same order, to new data.

        Useful for repeating a cleaning run on a fresh export (for example,
        next month's file) without rebuilding the pipeline by hand.

        Args:
            df (pandas.DataFrame): A different DataFrame to run the same
                cleaning steps on.

        Returns:
            CleaningHistory: A new history, built from fresh steps run on
            ``df``. The original history and its data are left untouched.
        """
        replayed = CleaningHistory()
        for index, step in enumerate(self._steps):
            replayed.apply(step.cleaner, df=df if index == 0 else None)
        return replayed

    def report(self):
        """Return a human-readable, step-by-step summary of this history.

        Returns:
            str: The same summary :attr:`CleaningPipeline.report` would
            print, built from the steps still in this history.
        """
        return str(self._report)

    def diff(self, other):
        """Compare this history against another to see where they differ.

        Args:
            other (CleaningHistory): The history to compare against.

        Returns:
            list[tuple[int, CleaningStep or None, CleaningStep or None]]: One
            entry per step position where the two histories differ, as
            ``(position, this_step, other_step)``. Either side is ``None``
            when one history has fewer steps than the other. Empty if every
            step matches.

        Raises:
            TypeError: If ``other`` is not a :class:`CleaningHistory`.
        """
        if not isinstance(other, CleaningHistory):
            raise TypeError(f"expected a CleaningHistory, got {type(other).__name__}")
        mismatches = []
        for i in range(max(len(self._steps), len(other._steps))):
            mine = self._steps[i] if i < len(self._steps) else None
            theirs = other._steps[i] if i < len(other._steps) else None
            if mine != theirs:
                mismatches.append((i, mine, theirs))
        return mismatches

    def _rebuild_report(self):
        """Recompute the CleaningReport from the steps that remain after an undo."""
        self._report.clear()
        for step in self._steps:
            self._report.record(
                step.cleaner.name, step.rows_before, step.rows_after,
                changes=step.rows_affected, details=step.message,
            )

    def __eq__(self, other):
        """Two histories are equal if they ran the exact same steps, in the same order.

        Args:
            other: The object to compare with.

        Returns:
            bool: ``True`` if both histories applied the same sequence of cleaners.
        """
        if not isinstance(other, CleaningHistory):
            return NotImplemented
        return self._steps == other._steps

    def __len__(self):
        """Return the number of steps applied so far."""
        return len(self._steps)

    def __iter__(self):
        """Loop over the applied steps, in order."""
        return iter(self._steps)

    def __getitem__(self, index):
        """Get a step by position, e.g. ``history[0]`` or ``history[-1]``."""
        return self._steps[index]

    def __repr__(self):
        """Return a readable representation listing each step."""
        inner = ", ".join(repr(s) for s in self._steps)
        return f"CleaningHistory([{inner}])"

    __hash__ = None
