"""
CleaningPipeline - run a list of cleaners on a DataFrame, one after another.
"""

from .base import BaseCleaner
from .report import CleaningReport


class CleaningPipeline:
    """Holds a list of cleaners (composition) and a CleaningReport
    (also composition), and runs them in order.

    It calls .clean() on each cleaner through the BaseCleaner interface
    without caring what specific cleaner it actually is - that's the
    polymorphism part.

    Example:
        pipeline = CleaningPipeline()
        pipeline.add(IQROutlierDetector()).add(MissingValueImputer())
        clean_df = pipeline.run(df)
        print(pipeline.report)
    """

    def __init__(self, cleaners=None):
        self._cleaners = []
        self._report = CleaningReport()
        for cleaner in cleaners or []:
            self.add(cleaner)

    @property
    def cleaners(self):
        return list(self._cleaners)

    @property
    def report(self):
        return self._report

    def add(self, cleaner):
        """Add a cleaner to the end of the pipeline. Returns self so calls can chain."""
        if not isinstance(cleaner, BaseCleaner):
            raise TypeError(f"only BaseCleaner objects can be added, got {type(cleaner).__name__}")
        self._cleaners.append(cleaner)
        return self

    def run(self, df):
        """Run every cleaner in order. Original df is never touched."""
        BaseCleaner._check_df(df)
        self._report.clear()
        result = df
        for cleaner in self._cleaners:
            before = len(result)
            result = cleaner.clean(result)
            self._report.record(
                cleaner.name, before, len(result),
                changes=cleaner.rows_affected,
                details=cleaner.log[-1] if cleaner.log else "",
            )
        return result

    def __add__(self, other):
        """pipeline + cleaner or pipeline + pipeline -> a new, longer pipeline (original unchanged)."""
        if isinstance(other, CleaningPipeline):
            return CleaningPipeline(self._cleaners + other._cleaners)
        if isinstance(other, BaseCleaner):
            return CleaningPipeline(self._cleaners + [other])
        return NotImplemented

    def __len__(self):
        """Number of cleaners in the pipeline."""
        return len(self._cleaners)

    def __iter__(self):
        """Loop over the cleaners, in order."""
        return iter(self._cleaners)

    def __getitem__(self, index):
        """Get a cleaner by position, e.g. pipeline[0]."""
        return self._cleaners[index]

    def __repr__(self):
        """Lists out every cleaner currently in the pipeline."""
        inner = ", ".join(repr(c) for c in self._cleaners)
        return f"CleaningPipeline([{inner}])"
