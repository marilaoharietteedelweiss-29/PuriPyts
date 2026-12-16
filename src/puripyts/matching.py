"""
MarkupStripper - removes HTML markup while preserving valid text.

Uses a custom state machine to identify HTML tags, quoted attributes,
comments, and script or style blocks.
"""

import html
import re

import pandas as pd

from .base import BaseCleaner

_WHITESPACE_RUN = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")
_TAG_START = re.compile(r"</?([A-Za-z][A-Za-z0-9:_-]*)(?=[\s/>])")


def strip_markup(text):
    """Remove HTML markup while preserving ordinary text."""
    if not isinstance(text, str) or not text:
        return text

    lowered = text.lower()
    out_chars = []
    i, n = 0, len(text)
    in_tag = False
    in_quote = None
    skip_until = None

    while i < n:
        if skip_until is not None:
            end = lowered.find(skip_until, i)

            if end == -1:
                break

            i = end + len(skip_until)
            skip_until = None
            in_tag = False
            continue

        ch = text[i]

        if ch == "<" and not in_tag:
            tag = _TAG_START.match(text, i)

            if lowered.startswith("<!--", i):
                skip_until = "-->"

            elif tag and tag.group(1).lower() == "script" and text[i + 1] != "/":
                skip_until = "</script>"

            elif tag and tag.group(1).lower() == "style" and text[i + 1] != "/":
                skip_until = "</style>"

            elif not tag and not lowered.startswith(("<!", "<?"), i):
                out_chars.append(ch)
                i += 1
                continue

            in_tag = True
            i += 1
            continue

        # Track quoted attributes inside HTML tags.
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
    unescaped = html.unescape(stripped)

    collapsed = _WHITESPACE_RUN.sub(" ", unescaped)
    collapsed = _BLANK_LINES.sub("\n\n", collapsed)

    return collapsed.strip()


class MarkupStripper(BaseCleaner):
    """Remove HTML markup from selected text columns.

    Args:
        columns: Columns to clean. Defaults to all text columns.
        name: Optional label for the cleaner.
    """

    def __init__(self, columns=None, name=None):
        """Initialize the cleaner with the selected columns."""
        super().__init__(name)
        self._columns = list(columns) if columns is not None else None

    @property
    def columns(self):
        """Return a copy of the selected columns."""
        return None if self._columns is None else list(self._columns)

    def _params(self):
        """Return the cleaner's configuration parameters."""
        return {"columns": self._columns}

    def _text_columns(self, df):
        """Identify and validate the columns to clean."""
        if self._columns is not None:
            missing = [c for c in self._columns if c not in df.columns]

            if missing:
                raise KeyError(f"columns not found in DataFrame: {missing}")

            return self._columns

        return [
            c for c in df.columns
            if pd.api.types.is_object_dtype(df[c])
            or pd.api.types.is_string_dtype(df[c])
        ]

    def clean(self, df):
        """Apply the custom markup removal algorithm to selected columns."""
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
