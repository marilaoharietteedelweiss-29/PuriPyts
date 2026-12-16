"""
NearDuplicateDetector - identifies exact and near-duplicate rows.

Records may contain minor differences in spelling, capitalization,
or spacing. This cleaner uses our own StringMatcher algorithm to
detect similar records without relying on pandas cleaning functions.
"""

from .base import BaseCleaner
from .matching import StringMatcher


class NearDuplicateDetector(BaseCleaner):
    """Finds and removes exact or near-duplicate rows.

    Args:
        subset: Columns to compare. Defaults to all columns.
        threshold: Required similarity score. A value of 1.0 requires
            exact matches, while lower values allow near-matches.
        keep: Retains either the "first" or "last" duplicate record.
        matcher: StringMatcher used for similarity comparisons.
        name: Optional label for the cleaner.
    """

    def __init__(self, subset=None, threshold=1.0, keep="first", matcher=None, name=None):
        """Initialize and validate the detector settings."""
        super().__init__(name)
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 (exclusive) and 1")
        if keep not in ("first", "last"):
            raise ValueError("keep must be 'first' or 'last'")

        self._subset = list(subset) if subset is not None else None
        self._threshold = float(threshold)
        self._keep = keep
        self._matcher = matcher if matcher is not None else StringMatcher()

    @property
    def subset(self):
        """Return a copy of the selected comparison columns."""
        return None if self._subset is None else list(self._subset)

    @property
    def threshold(self):
        """Return the minimum similarity required to identify duplicates."""
        return self._threshold

    @property
    def keep(self):
        """Indicate which duplicate record should be retained."""
        return self._keep

    @property
    def matcher(self):
        """Return the StringMatcher used for text comparisons."""
        return self._matcher

    def _params(self):
        """Return settings used for object representation and equality."""
        return {"subset": self._subset, "threshold": self._threshold,
                "keep": self._keep, "matcher": self._matcher}

    def _columns(self, df):
        """Determine which dataset columns will be compared."""
        return self._subset if self._subset is not None else list(df.columns)

    def _matches(self, first, second):
        """Compare corresponding column values separately.

        Text values use StringMatcher for fuzzy matching, while
        non-text values require matching representations.
        """
        if self._threshold == 1.0:
            return repr(first) == repr(second)

        for a, b in zip(first, second):
            if isinstance(a, str) and isinstance(b, str):
                if not self._matcher.is_match(a, b, self._threshold):
                    return False
            elif repr(a) != repr(b):
                return False
        return True

    def _find_duplicate_positions(self, df):
        """Group duplicate rows using positions instead of index labels.

        Each row is compared with the representative of existing groups.
        Using positions prevents conflicts when index labels are repeated.
        """
        self._check_df(df)
        columns = self._columns(df)
        if not columns:
            raise ValueError("Select at least one column")

        groups = []
        for pos, row in enumerate(df[columns].itertuples(index=False, name=None)):
            for group in groups:
                if self._matches(row, group["row"]):
                    group["members"].append(pos)
                    break
            else:
                groups.append({"row": row, "members": [pos]})

        return [g["members"] for g in groups if len(g["members"]) > 1]

    def find_duplicates(self, df):
        """Return groups of duplicate index labels without modifying the dataset."""
        return [[df.index[i] for i in group]
                for group in self._find_duplicate_positions(df)]

    def clean(self, df):
        """Remove duplicates while retaining the first or last record.

        Determines which rows to retain using custom logic and returns
        a cleaned copy without modifying the original dataset.
        """
        to_drop = set()
        for members in self._find_duplicate_positions(df):
            victims = members[1:] if self._keep == "first" else members[:-1]
            to_drop.update(victims)

        keep_positions = [i for i in range(len(df)) if i not in to_drop]
        result = df.iloc[keep_positions].copy()
        self._record(len(to_drop), f"Removed {len(to_drop)} near-duplicate row(s)")
        return result
