"""Tests for MarkupStripper."""

import pandas as pd
import pytest

from puripyts import MarkupStripper
from puripyts.markup import strip_markup


def test_strips_simple_tags():
    assert strip_markup("<p>Hello</p>") == "Hello"


def test_unescapes_html_entities():
    assert strip_markup("<h1>Hello &amp; welcome</h1>") == "Hello & welcome"


def test_handles_attribute_with_arrow_inside_it():
    # the classic case plain "<[^>]+>" regex breaks on
    text = '<a title="click -> here">click</a>'
    assert strip_markup(text) == "click"


def test_removes_script_block_entirely():
    text = "before<script>var x = 1 < 2;</script>after"
    assert strip_markup(text) == "beforeafter"


def test_removes_style_block_entirely():
    text = "before<style>.a { color: red; }</style>after"
    assert strip_markup(text) == "beforeafter"


def test_removes_html_comments():
    text = "before<!-- a comment with > inside -->after"
    assert strip_markup(text) == "beforeafter"


def test_collapses_leftover_whitespace(html_text):
    result = strip_markup(html_text)
    assert "  " not in result  # no doubled-up spaces
    assert "Hello & welcome" in result
    assert "bold" in result
    assert "click" in result
    assert "var x" not in result  # script content is gone


def test_leaves_plain_text_alone():
    assert strip_markup("just plain text") == "just plain text"


def test_handles_non_string_input():
    assert strip_markup(None) is None
    assert strip_markup(5) == 5


def test_cleaner_on_a_dataframe_column(html_text):
    df = pd.DataFrame({"body": [html_text, "no tags here"]})
    out = MarkupStripper().clean(df)
    assert "<" not in out["body"].iloc[0]
    assert out["body"].iloc[1] == "no tags here"


def test_missing_column_raises():
    df = pd.DataFrame({"a": ["x"]})
    with pytest.raises(KeyError):
        MarkupStripper(columns=["nope"]).clean(df)


def test_original_df_not_modified(html_text):
    df = pd.DataFrame({"body": [html_text]})
    snapshot = df.copy()
    MarkupStripper().clean(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_preserves_comparison_symbols():
    """Ensure comparison symbols are preserved in plain text."""
    text = "2 < 3 and 5 > 4"
    assert strip_markup(text) == text


def test_preserves_content_of_similar_tag_names():
    """Ensure similar tag names do not trigger script removal."""
    text = "<scripture>Keep this</scripture>"
    assert strip_markup(text) == "Keep this"
