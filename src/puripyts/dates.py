"""
DateAmbiguityScanner - identifies ambiguous and invalid date strings.

Dates such as "03/04/2024" may follow either DD/MM/YYYY or MM/DD/YYYY.
This scanner identifies ambiguous dates and validates calendar values
without automatically guessing their intended format.
"""

import re

from .base import BaseCleaner

_DATE_PATTERN = re.compile(r"^\s*(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})\s*$")


def _valid_date(year, month, day):
    """Validate calendar dates, including leap-year rules."""
    if not 1 <= year <= 9999 or not 1 <= month <= 12:
        return False

    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days = [31, 29 if leap else 28, 31, 30, 31, 30,
            31, 31, 30, 31, 30, 31]

    return 1 <= day <= days[month - 1]


def _classify(date_string):
    """Identify the date format and check whether its values are valid."""
    invalid = {"parsed": False, "ambiguous": False}

    if not isinstance(date_string, str):
        return invalid

    match = _DATE_PATTERN.match(date_string)
    if not match:
        return invalid

    first, second, third = (int(match.group(i)) for i in (1, 2, 3))

    if len(match.group(1)) == 4 or first > 31:
        year, month, day = first, second, third
        style = "ymd"

    elif len(match.group(3)) == 4 or third > 31:
        year = third

        if first > 12:
            day, month, style = first, second, "dmy"
        elif second > 12:
            month, day, style = first, second, "mdy"
        else:
            if not _valid_date(year, first, second):
                return invalid
            return {"parsed": True, "ambiguous": True, "year": year,
                    "field_a": first, "field_b": second}
    else:
        return invalid

    if not _valid_date(year, month, day):
        return invalid

    return {"parsed": True, "ambiguous": False, "year": year,
            "month": month, "day": day, "style": style}


class DateAmbiguityScanner(BaseCleaner):
    """Scans date strings and identifies ambiguous values.

    Args:
        column: The column containing date strings.
        assume: Optional "day_first" or "month_first" format.
            Defaults to None, which only flags ambiguous dates.
        name: Optional label for the cleaner.
    """

    def __init__(self, column, assume=None, name=None):
        """Initialize the scanner and validate the selected date format."""
        super().__init__(name)
        if assume not in (None, "day_first", "month_first"):
            raise ValueError("assume must be None, 'day_first', or 'month_first'")
        self._column = column
        self._assume = assume

    @property
    def column(self):
        """Return the column selected for date scanning."""
        return self._column

    @property
    def assume(self):
        """Return the preferred format for resolving ambiguous dates."""
        return self._assume

    def _params(self):
        """Return settings used for object representation and equality."""
        return {"column": self._column, "assume": self._assume}

    def scan(self, df):
        """Classify each date without modifying the original dataset."""
        self._check_df(df)
        if self._column not in df.columns:
            raise KeyError(f"column not found in DataFrame: {self._column!r}")
        return [_classify(v) for v in df[self._column]]

    def _resolve(self, info):
        """Convert valid dates to ISO format using the selected assumption."""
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
        """Flag ambiguous dates and optionally return resolved ISO dates."""
        classifications = self.scan(df)
        result = df.copy()

        ambiguous_flags = [c["ambiguous"] for c in classifications]
        result[f"{self._column}_ambiguous"] = ambiguous_flags

        if self._assume is not None:
            result[f"{self._column}_iso"] = [self._resolve(c) for c in classifications]

        flagged = sum(ambiguous_flags)
        self._record(flagged, f"Flagged {flagged} ambiguous date(s) in column '{self._column}'")
        return result
