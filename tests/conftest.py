"""Shared test fixtures for PuriPyts."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def messy_df():
    """A small dataset with missing values, duplicates, an outlier and messy text."""
    return pd.DataFrame({
        "name":  ["Ana", "Ben", "Carla", "Ben", "Dino", "Ella", "Faye", "Gio", "Hana", "Ivan"],
        "city":  ["  cebu city", "Mandaue ", "CEBU CITY", "Mandaue ", "lapu-lapu",
                  "Talisay  City", np.nan, "mandaue", "Cebu   City", "LAPU-LAPU"],
        "age":   [19, 20, np.nan, 20, 21, 19, 22, np.nan, 20, 21],
        "score": [88.0, 92.5, 79.0, 92.5, 85.0, np.nan, 90.0, 87.5, 999.0, 84.0],
    })


@pytest.fixture
def numbers_df():
    """Numeric data with one clear outlier (100) in column ``x``."""
    return pd.DataFrame({
        "x": [10, 11, 12, 13, 14, 15, 16, 17, 18, 100],
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    })
