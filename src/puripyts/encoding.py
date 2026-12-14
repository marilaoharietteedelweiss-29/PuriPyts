"""
MojibakeFixer - repairs text that got decoded with the wrong encoding.

"Mojibake" is the name for garbled text like "Ã©" showing up where "é"
should be. It usually happens when UTF-8 bytes get decoded as Latin-1 (or
Windows-1252) by mistake somewhere along the way (a classic Excel/CSV
export problem). There's a library called ftfy that fixes this really
well, but it uses a big lookup table of ~400 characters we didn't have
time to reproduce. What we built instead is a smaller version of the same
basic idea:

  1. Try re-encoding the (wrongly decoded) text back into the encoding it
     was probably misread as, then decoding THOSE bytes with the encoding
     it should have used in the first place.
  2. Score how "normal" the result looks compared to the original.
  3. If a candidate fix scores better, use it. Otherwise leave the text alone.

See: https://ftfy.readthedocs.io/en/latest/heuristic.html for how the real
version works - ours is the same core idea, just with a short, hand-picked
list of candidate encodings instead of a huge character table.
"""

import pandas as pd

from .base import BaseCleaner

# (encoding it was probably misread as, encoding it should have used)
# these two cover the vast majority of real-world mojibake we found while
# researching this
_CANDIDATE_ROUND_TRIPS = [
    ("latin-1", "utf-8"),
    ("cp1252", "utf-8"),
]

# short strings that show up a LOT in utf-8-as-latin1/cp1252 mojibake and
# almost never show up in normal text
_TELLTALE_MARKERS = ("Ã", "â€", "Â«", "Â»", "�")


def _badness(text):
    """Rough score for "how broken does this text look". Lower is better."""
    score = text.count("�") * 10  # the official "I couldn't decode this" character
    score += sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r")
    for marker in _TELLTALE_MARKERS:
        score += text.count(marker)
    return score


def fix_mojibake(text):
    """Try to repair one string. Safe to call directly on a plain string too."""
    if not isinstance(text, str) or not text:
        return text

    best = text
    best_score = _badness(text)

    for bad_encoding, good_encoding in _CANDIDATE_ROUND_TRIPS:
        try:
            candidate = text.encode(bad_encoding).decode(good_encoding)
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue  # that round trip just isn't possible for this string, skip it

        candidate_score = _badness(candidate)
        if candidate_score < best_score:
            best, best_score = candidate, candidate_score

    return best


class MojibakeFixer(BaseCleaner):
    """Scans text column(s) and repairs encoding mistakes where it can.

    Args:
        columns: which columns to fix. Defaults to every text/object column.
    """

    def __init__(self, columns=None, name=None):
        super().__init__(name)
        self._columns = list(columns) if columns is not None else None

    @property
    def columns(self):
        return None if self._columns is None else list(self._columns)

    def _params(self):
        return {"columns": self._columns}

    def _text_columns(self, df):
        if self._columns is not None:
            missing = [c for c in self._columns if c not in df.columns]
            if missing:
                raise KeyError(f"columns not found in DataFrame: {missing}")
            return self._columns
        return [c for c in df.columns if pd.api.types.is_object_dtype(df[c])
                or pd.api.types.is_string_dtype(df[c])]

    def clean(self, df):
        """Run fix_mojibake() over every value in the target text columns."""
        self._check_df(df)
        result = df.copy()
        changed = 0

        for col in self._text_columns(df):
            original = result[col]
            fixed = original.map(fix_mojibake)
            changed += int(((original != fixed) & original.notna()).sum())
            result[col] = fixed

        self._record(changed, f"Fixed encoding on {changed} value(s)")
        return result
