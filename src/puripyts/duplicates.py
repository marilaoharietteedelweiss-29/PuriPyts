"""
NearDuplicateDetector - catches duplicate rows that aren't byte-for-byte
identical.

pandas' drop_duplicates() only catches EXACT matches. That misses stuff
like "John Smith" vs "john smith " vs "Jon Smith" (typo) showing up as
three different people in your data when it's really one. This cleaner
uses our StringMatcher to catch those too, with an adjustable threshold
for how close is "close enough".
"""

from .base import BaseCleaner
from .matching import StringMatcher


class NearDuplicateDetector(BaseCleaner):
    """Finds and removes duplicate rows, exact or near-exact.

    Args:
        subset: columns to build the comparison key from. Defaults to
            every column.
        threshold: how similar two rows need to be (0-1) to count as
            duplicates. 1.0 means only exact matches (same as pandas'
            drop_duplicates), anything lower starts catching typos/case
            differences too. 0.9-0.95 is usually a safe starting point.
        keep: "first" or "last" - which row in a duplicate group survives.
        matcher: a StringMatcher to use for comparisons. If you don't pass
            one we make our own with default settings.
    """

    def __init__(self, subset=None, threshold=1.0, keep="first", matcher=None, name=None):
        super().__init__(name)
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 (exclusive) and 1")
        if keep not in ("first", "last"):
            raise ValueError(f"keep must be 'first' or 'last', got {keep!r}")
        self._subset = list(subset) if subset is not None else None
        self._threshold = float(threshold)
        self._keep = keep
        self._matcher = matcher if matcher is not None else StringMatcher()

    @property
    def subset(self):
        return None if self._subset is None else list(self._subset)

    @property
    def threshold(self):
        return self._threshold

    @property
    def keep(self):
        return self._keep

    @property
    def matcher(self):
        return self._matcher

    def _params(self):
        return {"subset": self._subset, "threshold": self._threshold, "keep": self._keep}

    def _columns(self, df):
        return self._subset if self._subset is not None else list(df.columns)

    def _signature(self, row, columns):
        """Turn a row into one string we can run through the matcher."""
        return " ".join(str(row[c]) for c in columns)

    def find_duplicates(self, df):
        """Return the groups of rows that were flagged as duplicates of each other.

        Doesn't remove anything, just useful to see what clean() would act on.

        Returns a list of lists of index labels, one inner list per group
        that has 2+ members.
        """
        self._check_df(df)
        columns = self._columns(df)
        signatures = {idx: self._signature(row, columns) for idx, row in df.iterrows()}

        groups = []  # list of {"rep_idx": idx, "rep_sig": sig, "members": [idx, ...]}
        for idx, sig in signatures.items():
            if self._threshold >= 1.0:
                # fast path: exact match only, no point calling the matcher
                match = next((g for g in groups if g["rep_sig"] == sig), None)
            else:
                match = next(
                    (g for g in groups if self._matcher.is_match(sig, g["rep_sig"], self._threshold)),
                    None,
                )
            if match is not None:
                match["members"].append(idx)
            else:
                groups.append({"rep_idx": idx, "rep_sig": sig, "members": [idx]})

        return [g["members"] for g in groups if len(g["members"]) > 1]

    def clean(self, df):
        """Drop every duplicate in a group except the one `keep` says to keep."""
        self._check_df(df)
        groups = self.find_duplicates(df)

        to_drop = set()
        for members in groups:
            victims = members[1:] if self._keep == "first" else members[:-1]
            to_drop.update(victims)

        result = df.drop(index=list(to_drop))
        self._record(len(to_drop), f"Removed {len(to_drop)} near-duplicate row(s)")
        return result
