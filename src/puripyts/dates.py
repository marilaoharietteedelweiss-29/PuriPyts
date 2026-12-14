"""
DateAmbiguityScanner - flags dates that are genuinely ambiguous instead of
silently guessing.

The problem: "03/04/2024" could mean March 4th OR April 3rd and there's no
way to know just from looking at it - it depends on whether whoever typed
it was using MM/DD/YYYY or DD/MM/YYYY. pandas.to_datetime() and libraries
like dateparser will parse it anyway using a default assumption, which
means it can silently get the date wrong and you'd never know. This class
instead tells you exactly which values in a column are actually ambiguous,
so a human can make the call instead of the computer guessing quietly.

A date is NOT ambiguous if one of the first two numbers is over 12 (it has
to be the day then, since there's no 13th month), or if the first field
looks like a 4-digit year already (ISO style, yyyy-mm-dd).
"""

import re

from .base import BaseCleaner

# matches things like 03/04/2024, 3-4-24, 2024.03.04, etc.
_DATE_PATTERN = re.compile(r"^\s*(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})\s*$")


def _classify(date_string):
    """Look at a single date string and figure out if it's ambiguous.

    Returns a dict with: parsed (bool, did it even look like a date),
    ambiguous (bool), and the three numeric fields if it parsed.
    """
    if not isinstance(date_string, str):
        return {"parsed": False, "ambiguous": False}

    match = _DATE_PATTERN.match(date_string)
    if not match:
        return {"parsed": False, "ambiguous": False}

    first, second, third = (int(match.group(i)) for i in (1, 2, 3))

    # ISO-ish: first field is clearly a year (4 digits, or > 31 which can't be a day/month)
    if len(match.group(1)) == 4 or first > 31:
        return {"parsed": True, "ambiguous": False, "year": first, "month": second, "day": third, "style": "ymd"}

    # last field is clearly the year
    if len(match.group(3)) == 4 or third > 31:
        year = third
        if first > 12:
            return {"parsed": True, "ambiguous": False, "year": year, "month": second, "day": first, "style": "dmy"}
        if second > 12:
            return {"parsed": True, "ambiguous": False, "year": year, "month": first, "day": second, "style": "mdy"}
        # both <= 12, could be either order
        return {"parsed": True, "ambiguous": True, "year": year, "field_a": first, "field_b": second}

    # couldn't even tell which field is the year - treat as unparsed rather
    # than guess wildly
    return {"parsed": False, "ambiguous": False}


class DateAmbiguityScanner(BaseCleaner):
    """Scans a text column of dates and flags which ones are ambiguous.

    Doesn't silently resolve anything by default - clean() just adds a
    column of True/False flags. Pass assume="day_first" or
    assume="month_first" if you also want a best-guess resolved date for
    the ambiguous ones (the unambiguous ones get resolved correctly either
    way, since there's nothing to guess there).

    Args:
        column: the column of date strings to check.
        assume: None (just flag, don't resolve), "day_first", or "month_first".
    """

    def __init__(self, column, assume=None, name=None):
        super().__init__(name)
        if assume not in (None, "day_first", "month_first"):
            raise ValueError("assume must be None, 'day_first', or 'month_first'")
        self._column = column
        self._assume = assume

    @property
    def column(self):
        return self._column

    @property
    def assume(self):
        return self._assume

    def _params(self):
        return {"column": self._column, "assume": self._assume}

    def scan(self, df):
        """Return one classification dict per row, same order as df."""
        self._check_df(df)
        if self._column not in df.columns:
            raise KeyError(f"column not found in DataFrame: {self._column!r}")
        return [_classify(v) for v in df[self._column]]

    def _resolve(self, info):
        if not info["parsed"]:
            return None
        if not info["ambiguous"]:
            return f"{info['year']:04d}-{info['month']:02d}-{info['day']:02d}"
        if self._assume is None:
            return None
        if self._assume == "day_first":
            day, month = info["field_a"], info["field_b"]
        else:
            month, day = info["field_a"], info["field_b"]
        return f"{info['year']:04d}-{month:02d}-{day:02d}"

    def clean(self, df):
        """Add <column>_ambiguous (bool) and, if assume is set, <column>_iso (resolved date)."""
        self._check_df(df)
        classifications = self.scan(df)
        result = df.copy()

        ambiguous_flags = [c["ambiguous"] for c in classifications]
        result[f"{self._column}_ambiguous"] = ambiguous_flags

        if self._assume is not None:
            result[f"{self._column}_iso"] = [self._resolve(c) for c in classifications]

        flagged = sum(ambiguous_flags)
        self._record(flagged, f"Flagged {flagged} ambiguous date(s) in column '{self._column}'")
        return result
