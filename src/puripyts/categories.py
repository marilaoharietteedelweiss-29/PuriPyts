"""
CategoryNormalizer - cleans up messy category/text columns where the same
real value got typed in different ways.

Classic example: a "status" column with "n/a", "N/A", "NA", "not
applicable" all meaning the same thing, or a "city" column with typos.
pandas has nothing built in for this - you'd normally have to write your
own .replace() dictionary by hand and hope you caught every variant. This
automates finding those variants using the same StringMatcher used by
NearDuplicateDetector (that's the whole reason we pulled StringMatcher out
into its own class instead of writing it twice).
"""

from collections import Counter

from .base import BaseCleaner
from .matching import StringMatcher


class CategoryNormalizer(BaseCleaner):
    """Groups similar values in a column and replaces them with one canonical spelling.

    Args:
        column: the column to clean.
        canonical: optional list of "correct" values to snap close matches
            onto. If not given, we figure out the canonical spelling
            ourselves (the most common value in each group of similar
            values wins).
        threshold: how similar two values need to be to get grouped
            together. Same scale as StringMatcher.similarity (0-1).
        matcher: a StringMatcher instance, or we make a default one.
    """

    def __init__(self, column, canonical=None, threshold=0.8, matcher=None, name=None):
        super().__init__(name)
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 (exclusive) and 1")
        self._column = column
        self._canonical = list(canonical) if canonical is not None else None
        self._threshold = float(threshold)
        self._matcher = matcher if matcher is not None else StringMatcher()
        self._mapping = {}  # filled in after clean() runs, see .mapping property

    @property
    def column(self):
        return self._column

    @property
    def canonical(self):
        return None if self._canonical is None else list(self._canonical)

    @property
    def threshold(self):
        return self._threshold

    @property
    def mapping(self):
        """What got replaced with what, from the last clean() call. Mostly for debugging/reports."""
        return dict(self._mapping)

    def _params(self):
        return {"column": self._column, "canonical": self._canonical, "threshold": self._threshold}

    def _build_mapping_against_canonical(self, values):
        mapping = {}
        for value in values:
            best, best_score = value, 0.0
            for candidate in self._canonical:
                score = self._matcher.similarity(value, candidate)
                if score > best_score:
                    best, best_score = candidate, score
            mapping[value] = best if best_score >= self._threshold else value
        return mapping

    def _build_mapping_auto(self, values):
        # count how often each exact value shows up so we can pick the most
        # common spelling as the "canonical" one for each cluster
        counts = Counter(values)
        clusters = self._matcher.cluster(list(counts.keys()), self._threshold)

        # clusters maps value -> representative (whichever value was seen
        # first in that group). We want the MOST COMMON value in the group
        # to be canonical instead, not just whichever came first.
        groups = {}
        for value, rep in clusters.items():
            groups.setdefault(rep, []).append(value)

        mapping = {}
        for rep, members in groups.items():
            winner = max(members, key=lambda v: counts[v])
            for member in members:
                mapping[member] = winner
        return mapping

    def clean(self, df):
        """Replace messy values in the target column with their canonical form."""
        self._check_df(df)
        if self._column not in df.columns:
            raise KeyError(f"column not found in DataFrame: {self._column!r}")

        result = df.copy()
        series = result[self._column]
        all_values = series.dropna().astype(str).tolist()  # keep repeats - we need counts

        if self._canonical:
            self._mapping = self._build_mapping_against_canonical(set(all_values))
        else:
            self._mapping = self._build_mapping_auto(all_values)

        changed = 0

        def apply_mapping(value):
            nonlocal changed
            if value is None or (isinstance(value, float) and value != value):  # NaN check
                return value
            replacement = self._mapping.get(str(value), value)
            if replacement != value:
                changed += 1
            return replacement

        result[self._column] = series.map(apply_mapping)
        self._record(changed, f"Normalized {changed} value(s) in column '{self._column}'")
        return result
