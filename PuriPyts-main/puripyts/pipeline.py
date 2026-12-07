"""Run several cleaners in order."""

from .base import BaseCleaner
from .report import CleaningReport


class CleaningPipeline:
    """Run a sequence of cleaners on a DataFrame, one after another.

    The pipeline *contains* cleaners and a :class:`CleaningReport`
    (composition). It calls :meth:`BaseCleaner.clean` on each cleaner
    without needing to know which kind of cleaner it is (polymorphism).

    Args:
        cleaners (list[BaseCleaner], optional): Cleaners to start with.

    Example:
        >>> pipeline = CleaningPipeline()
        >>> pipeline.add(MissingValueHandler()).add(DuplicateRemover())
        >>> clean_df = pipeline.run(df)
        >>> print(pipeline.report)
    """

    def __init__(self, cleaners=None):
        """Create a pipeline, optionally starting with a list of cleaners."""
        self._cleaners = []
        self._report = CleaningReport()
        for cleaner in cleaners or []:
            self.add(cleaner)

    @property
    def cleaners(self):
        """list[BaseCleaner]: A copy of the cleaners in this pipeline."""
        return list(self._cleaners)

    @property
    def report(self):
        """CleaningReport: The report from the most recent :meth:`run`."""
        return self._report

    def add(self, cleaner):
        """Add a cleaner to the end of the pipeline.

        Args:
            cleaner (BaseCleaner): The cleaner to add.

        Returns:
            CleaningPipeline: This pipeline, so calls can be chained.

        Raises:
            TypeError: If ``cleaner`` is not a :class:`BaseCleaner`.
        """
        if not isinstance(cleaner, BaseCleaner):
            raise TypeError(
                f"only BaseCleaner objects can be added, got {type(cleaner).__name__}"
            )
        self._cleaners.append(cleaner)
        return self

    def run(self, df):
        """Run every cleaner in order and record the results.

        Args:
            df (pandas.DataFrame): The data to clean. It is not modified.

        Returns:
            pandas.DataFrame: The fully cleaned data.
        """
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
        """Create a new pipeline with a cleaner (or another pipeline) added.

        ``pipeline + DuplicateRemover()`` returns a new pipeline and leaves
        the original unchanged.

        Args:
            other (BaseCleaner or CleaningPipeline): What to add.

        Returns:
            CleaningPipeline: A new, longer pipeline.
        """
        if isinstance(other, CleaningPipeline):
            return CleaningPipeline(self._cleaners + other._cleaners)
        if isinstance(other, BaseCleaner):
            return CleaningPipeline(self._cleaners + [other])
        return NotImplemented

    def __len__(self):
        """Return the number of cleaners in the pipeline."""
        return len(self._cleaners)

    def __iter__(self):
        """Loop over the cleaners in order."""
        return iter(self._cleaners)

    def __getitem__(self, index):
        """Get a cleaner by position, e.g. ``pipeline[0]``."""
        return self._cleaners[index]

    def __repr__(self):
        """Return a readable representation listing each cleaner."""
        inner = ", ".join(repr(c) for c in self._cleaners)
        return f"CleaningPipeline([{inner}])"
