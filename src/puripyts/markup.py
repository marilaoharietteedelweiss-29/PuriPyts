"""
MarkupStripper - removes HTML tags from text, without using BeautifulSoup
or lxml.

The "obvious" way to strip HTML tags is a regex like re.sub('<[^>]+>', '',
text). The problem is that breaks on stuff like:

    <a title="click here -> now">link</a>

because the '>' inside the attribute value closes the regex match early,
chopping the text in a weird spot. A proper parser handles this because it
understands "inside a tag" vs "inside text" as actual state, not just
pattern matching. We don't need a whole HTML parser for this project, but
we do need something a step up from a single regex, so this is a small
hand-written state machine: it walks through the string character by
character and tracks whether it's currently "inside a tag" or not, plus
special handling so <script>, <style>, and HTML comments get skipped
completely (their contents aren't real page text).
"""

import html
import re

import pandas as pd

from .base import BaseCleaner

_WHITESPACE_RUN = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def strip_markup(text):
    """Strip HTML tags out of one string. Safe to call on a plain string directly."""
    if not isinstance(text, str) or not text:
        return text

    lowered = text.lower()
    out_chars = []
    i, n = 0, len(text)
    in_tag = False
    in_quote = None  # None, or the quote character (' or ") we're currently inside
    skip_until = None  # set to "</script>", "</style>", or "-->" while inside one of those

    while i < n:
        if skip_until is not None:
            end = lowered.find(skip_until, i)
            if end == -1:
                break  # unterminated block - just bail, rest of the string is unreliable anyway
            i = end + len(skip_until)
            skip_until = None
            in_tag = False
            continue

        ch = text[i]

        if ch == "<" and not in_tag:
            if lowered.startswith("<!--", i):
                skip_until = "-->"
            elif lowered.startswith("<script", i):
                skip_until = "</script>"
            elif lowered.startswith("<style", i):
                skip_until = "</style>"
            in_tag = True
            i += 1
            continue

        # a quoted attribute value can contain a literal '>' (e.g.
        # title="click -> here") - a plain regex strips at that '>' by
        # mistake and chops the text in a weird spot. Tracking quote state
        # is the fix: while inside quotes, '>' doesn't end the tag.
        if in_tag and ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            i += 1
            continue

        if ch == ">" and in_tag and in_quote is None:
            in_tag = False
            i += 1
            continue

        if not in_tag:
            out_chars.append(ch)
        i += 1

    stripped = "".join(out_chars)
    # turn things like &amp; and &#39; back into normal characters - this part
    # IS just a stdlib call, the tag-tracking logic above is the actual
    # algorithm we wrote
    unescaped = html.unescape(stripped)

    # tags leave behind extra blank lines / runs of spaces where they used to be
    collapsed = _WHITESPACE_RUN.sub(" ", unescaped)
    collapsed = _BLANK_LINES.sub("\n\n", collapsed)
    return collapsed.strip()


class MarkupStripper(BaseCleaner):
    """Strips HTML tags out of text column(s).

    Args:
        columns: which columns to clean. Defaults to every text/object column.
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
        """Run strip_markup() over every value in the target text columns."""
        self._check_df(df)
        result = df.copy()
        changed = 0

        for col in self._text_columns(df):
            original = result[col]
            stripped = original.map(strip_markup)
            changed += int(((original != stripped) & original.notna()).sum())
            result[col] = stripped

        self._record(changed, f"Stripped markup from {changed} value(s)")
        return result
