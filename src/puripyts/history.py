"""
CleaningHistory - runs a list of cleaners on a DataFrame, and remembers
everything well enough to undo it, replay the whole sequence on a new
DataFrame, or compare two runs. This is the part of this project that
pandas itself deliberately doesn't do.

A plain chain of cleaners (something like `.pipe()`) cleans your data and
tells you what it did, but once it's done running, that's it - there's no
way to undo a step, re-run the same steps on a different file, or check
whether two cleaning runs did the same thing. We looked into this before
building it: pandas' maintainers actually closed a GitHub issue asking for
Git-like undo in pandas, saying it's out of scope for the core library.
So this is our attempt at that missing feature, built on top of our own
cleaners.

How undo actually works: before each cleaner runs, we save a copy of the
DataFrame as it was right then. Undoing a step just means throwing away
whatever happened and going back to that saved copy. We thought about
trying to mathematically reverse each operation instead (e.g. figuring out
exactly which rows got removed and re-inserting them) but that gets
complicated fast and is easy to get subtly wrong, so we went with "just
keep a snapshot" - simpler, and it's always correct no matter what the
cleaner actually did internally. The tradeoff is memory: if your DataFrame
is huge, keeping a snapshot per step adds up. Fine for the sizes of data
this project is meant to handle.
"""

from .base import BaseCleaner
from .report import CleaningReport


class CleaningStep:
    """One completed step: which cleaner ran, and a snapshot of the data
    from right before it ran (that's what makes undo possible).

    We freeze the cleaner's log message and rows_affected count into this
    object at creation time instead of reading them live off the cleaner
    later - if we didn't, re-using the same cleaner object during
    replay() would quietly overwrite the message on OLD steps too, since
    they'd all be reading from the same mutable cleaner. Took us a bit to
    realize that bug could happen before we caught it.
    """

    def __init__(self, cleaner, before, rows_before, rows_after):
        self._cleaner = cleaner
        self._before = before
        self._rows_before = int(rows_before)
        self._rows_after = int(rows_after)
        self._rows_affected = cleaner.rows_affected
        log = cleaner.log
        self._message = log[-1] if log else ""

    @property
    def cleaner(self):
        return self._cleaner

    @property
    def rows_before(self):
        return self._rows_before

    @property
    def rows_after(self):
        return self._rows_after

    @property
    def rows_affected(self):
        return self._rows_affected

    @property
    def message(self):
        return self._message

    def undo(self):
        """Data as it was right before this step ran. Returns a fresh copy each time."""
        return self._before.copy()

    def __repr__(self):
        """e.g. "DuplicateDetector(...) -> Removed 1 duplicate row(s)"."""
        if self._message:
            return f"{self._cleaner!r} -> {self._message}"
        return repr(self._cleaner)

    def __eq__(self, other):
        """Same cleaner type + same settings = "same step" (not literally same output)."""
        if not isinstance(other, CleaningStep):
            return NotImplemented
        return self._cleaner == other._cleaner

    __hash__ = None


class CleaningHistory:
    """Holds a list of cleaners (composition) and a CleaningReport (also
    composition), runs them in order through the BaseCleaner interface
    without caring what specific cleaner any of them actually is (that's
    the polymorphism part) - and on top of that, remembers every step well
    enough to undo it, replay it on new data, or diff it against another
    history.

    Example:
        history = CleaningHistory()
        clean_df = history.apply(MarkupStripper(), raw_df)
        clean_df = history.apply(CategoryNormalizer("status"))
        len(history)                     # 2
        history[0]                       # MarkupStripper(...) -> Stripped markup from N value(s)
        clean_df = history.undo_last()   # back to right after MarkupStripper
        replayed = history.replay(other_df)  # same two steps, different data
    """

    def __init__(self, cleaners=None):
        self._cleaners = []
        self._report = CleaningReport()
        self._steps = []
        self._current = None
        for cleaner in cleaners or []:
            self.add(cleaner)

    @property
    def cleaners(self):
        return list(self._cleaners)

    @property
    def steps(self):
        return list(self._steps)

    @property
    def current(self):
        """The data after every step applied so far. None if nothing's run yet."""
        return self._current

    def add(self, cleaner):
        """Add a cleaner to the end of the list. Returns self so calls can chain."""
        if not isinstance(cleaner, BaseCleaner):
            raise TypeError(f"only BaseCleaner objects can be added, got {type(cleaner).__name__}")
        self._cleaners.append(cleaner)
        return self

    def apply(self, cleaner, df=None):
        """Run one cleaner and save a step we can undo later.

        df is only needed the first time you call apply() - after that it
        just keeps going from wherever the history currently is.
        """
        if df is not None:
            BaseCleaner._check_df(df)
            self._current = df
        if self._current is None:
            raise ValueError("apply() needs a DataFrame the first time it's called")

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
        """Run every cleaner currently in the list, in order, on a fresh DataFrame.

        Equivalent to calling apply() once per cleaner already added - the
        difference is this starts a brand new run, wiping any steps/undo
        history from before.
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
        """Undo the most recent step."""
        if not self._steps:
            raise IndexError("no steps to undo")
        self._cleaners.pop()
        step = self._steps.pop()
        self._current = step.undo()
        self._rebuild_report()
        return self._current

    def undo_to(self, step_index):
        """Keep undoing until only step_index steps are left (0 = undo everything)."""
        if step_index < 0 or step_index > len(self._steps):
            raise ValueError(f"step_index must be between 0 and {len(self._steps)}, got {step_index}")
        while len(self._steps) > step_index:
            self.undo_last()
        return self._current

    def replay(self, df):
        """Re-run the same sequence of cleaners on a different DataFrame.

        Handy for e.g. cleaning next month's export the same way you
        cleaned this month's, without rebuilding the sequence by hand.
        Returns a brand new CleaningHistory - this one is left alone.
        """
        replayed = CleaningHistory()
        for index, step in enumerate(self._steps):
            replayed.apply(step.cleaner, df=df if index == 0 else None)
        return replayed

    def report(self):
        """The run's report, formatted as a printable string."""
        return str(self._report)

    def diff(self, other):
        """Compare this history to another one, step by step.

        Returns a list of (position, this_step, other_step) for every
        spot where they don't match. Empty list = they ran identical
        steps in the same order.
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
        """After an undo we can't just pop the last report entry and call it a day in a
        clean way, so we just rebuild the whole report from whatever steps are left."""
        self._report.clear()
        for step in self._steps:
            self._report.record(
                step.cleaner.name, step.rows_before, step.rows_after,
                changes=step.rows_affected, details=step.message,
            )

    def __add__(self, other):
        """history + cleaner or history + history -> a new, longer CleaningHistory
        (original unchanged, and nothing has actually run yet on the new one)."""
        if isinstance(other, CleaningHistory):
            return CleaningHistory(self._cleaners + other._cleaners)
        if isinstance(other, BaseCleaner):
            return CleaningHistory(self._cleaners + [other])
        return NotImplemented

    def __eq__(self, other):
        """Two histories are equal if they ran the exact same steps, in the same order."""
        if not isinstance(other, CleaningHistory):
            return NotImplemented
        return self._steps == other._steps

    def __len__(self):
        """Number of steps applied so far."""
        return len(self._steps)

    def __iter__(self):
        """Loop over the applied steps, in order."""
        return iter(self._steps)

    def __getitem__(self, index):
        """Get a step by position, e.g. history[0] or history[-1]."""
        return self._steps[index]

    def __repr__(self):
        """Lists out every step applied so far."""
        inner = ", ".join(repr(s) for s in self._steps)
        return f"CleaningHistory([{inner}])"

    __hash__ = None
