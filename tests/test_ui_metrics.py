"""Tests for components.metrics's pure formatting helpers."""
from __future__ import annotations

import math

import pandas as pd

from components import metrics


def test_format_count_adds_thousands_separator():
    assert metrics.format_count(50000) == "50,000"


def test_format_count_none_is_em_dash():
    assert metrics.format_count(None) == "—"


def test_format_stars_formats_two_decimals_with_symbol():
    assert metrics.format_stars(4.3678) == "4.37 ★"


def test_format_stars_handles_none_and_nan():
    assert metrics.format_stars(None) == "—"
    assert metrics.format_stars(math.nan) == "—"


def test_format_stars_handles_pandas_na():
    """pandas nullable dtypes (Float64/Int64) return pd.NA, not float nan, for a
    missing mean -- `pd.NA != pd.NA` raises TypeError, so a plain NaN check
    isn't enough; must use pd.isna()."""
    assert metrics.format_stars(pd.NA) == "—"


def test_format_percent_handles_pandas_na():
    assert metrics.format_percent(pd.NA) == "—"


def test_format_percent_formats_one_decimal():
    assert metrics.format_percent(0.792) == "79.2%"


def test_format_percent_none_is_em_dash():
    assert metrics.format_percent(None) == "—"


def test_format_count_of_formats_collection_length():
    assert metrics.format_count_of([1, 2, 3]) == "3"


def test_format_count_of_none_collection_is_em_dash():
    assert metrics.format_count_of(None) == "—"
