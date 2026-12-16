"""
CategoryNormalizer - standardizes inconsistent category values.

Values such as "active", "Active", and "ACTIVE" may represent the
same category. This cleaner uses StringMatcher to group similar
values and select a consistent spelling while preserving missing data.
"""

from collections import Counter

import pandas as pd

from .base import BaseCleaner
from .matching import StringMatcher


class CategoryNormalizer(BaseCleaner):
    """Groups similar values and replaces them with a canonical spelling.

    Args:
        column: The column to clean.
        canonical: Optional list of preferred category values.
            If not provided, the most common spelling is selected.
        threshold: Minimum similarity required to group values.
        matcher: Optional StringMatcher instance.
        name: Optional label for the cleaner.
    """

    def __init__(self, column, canonical=None, threshold=0.8, matcher=None, name=None):
        """Initialize the category normalizer and validate its settings."""
        super().__init__(name)
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 (exclusive) and 1")

        self._column = column
        self._canonical = list(canonical) if canonical is not None else None
        self._threshold = float(threshold)
        self._matcher = matcher if matcher is not None else StringMatcher()
        self._mapping = {}

    @property
    def column(self):
        """Return the column selected for normalization."""
        return self._column

    @property
    def canonical(self):
        """Return a copy of the preferred category values."""
        return None if self._canonical is None else list(self._canonical)

    @property
    def threshold(self):
        """Return the minimum similarity required to group values."""
        return self._threshold

    @property
    def mapping(self):
        """Return the value replacements from the latest cleaning operation."""
        return dict(self._mapping)

    def _params(self):
        """Return settings used for object representation and equality."""
        return {"column": self._column, "canonical": self._canonical,
                "threshold": self._threshold}

    def _build_mapping_against_canonical(self, values):
        """Match each value to the closest preferred category."""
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
        """Group similar values and select the most common spelling."""
        counts = Counter(values)
        clusters = self._matcher.cluster(list(counts.keys()), self._threshold)

        groups = {}
        for value, rep in clusters.items():
            groups.setdefault(rep, []).append(value)

        mapping = {}
        for members in groups.values():
            winner = max(members, key=lambda v: counts[v])
            for member in members:
                mapping[member] = winner
        return mapping

    def clean(self, df):
        """Normalize category values while preserving missing data.

        Builds a mapping using custom similarity comparisons and applies
        the replacements without modifying the original dataset.
        """
        self._check_df(df)
        if self._column not in df.columns:
            raise KeyError(f"column not found in DataFrame: {self._column!r}")

        result = df.copy()
        values = list(result[self._column])
        all_values = [str(value) for value in values if not pd.isna(value)]

        if self._canonical:
            self._mapping = self._build_mapping_against_canonical(set(all_values))
        else:
            self._mapping = self._build_mapping_auto(all_values)

        changed = 0
        cleaned = []

        for value in values:
            if pd.isna(value):
                cleaned.append(value)
                continue

            replacement = self._mapping.get(str(value), value)
            if replacement != value:
                changed += 1
            cleaned.append(replacement)

        result[self._column] = cleaned
        self._record(changed, f"Normalized {changed} value(s) in column '{self._column}'")
        return result
