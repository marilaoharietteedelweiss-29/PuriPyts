"""Shared fixtures for the test suite."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def messy_df():
    """Small dataset with near-duplicate names, missing values, and a messy status column."""
    return pd.DataFrame({
        "name":   ["Ana Cruz", "Ben Reyes", "ana cruz ", "Carla Diaz", "Ben  Reyes",
                   "Dino Santos", "Ella Tan", "Faye Lim", "Gio Reyes", "Hana Uy"],
        "status": ["active", "Active", "N/A", "inactive", "ACTIVE",
                   "n/a", "active", "Inactive", "not applicable", "active"],
        "age":    [19, 20, 19, np.nan, 20, 21, 19, 22, np.nan, 20],
        "score":  [88.0, 92.5, 88.0, 79.0, 92.5, 85.0, np.nan, 90.0, 999.0, 84.0],
    })


@pytest.fixture
def numbers_df():
    """Numeric data with one clear outlier (100) in column x."""
    return pd.DataFrame({
        "x": [10, 11, 12, 13, 14, 15, 16, 17, 18, 100],
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    })


@pytest.fixture
def dates_df():
    """Mix of unambiguous and genuinely ambiguous date strings."""
    return pd.DataFrame({
        "signup": ["2024-01-15", "13/02/2024", "03/04/2024", "01/01/2024", "not a date"],
    })


@pytest.fixture
def mojibake_text():
    """"café" and "naïve" mangled as if UTF-8 bytes got decoded as Latin-1."""
    return "cafÃ© naÃ¯ve"


@pytest.fixture
def html_text():
    return (
        "<html><body>\n"
        "  <!-- a comment with a > inside it -->\n"
        "  <h1>Hello &amp; welcome</h1>\n"
        "  <p>Some <b>bold</b> text with a link: "
        "<a title=\"click -> here\">click</a></p>\n"
        "  <script>var x = 1 < 2;</script>\n"
        "</body></html>"
    )
