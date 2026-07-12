"""Tests for components.tables's pure filter/paginate logic (render_table and
download_json_button call Streamlit widgets and are covered by the AppTest
smoke tests in test_ui_smoke.py instead)."""
from __future__ import annotations

import pandas as pd

from components import tables


def test_filter_by_search_matches_case_insensitively_across_columns():
    df = pd.DataFrame({"hotel_name": ["Grand Lisbon", "Ocean View"], "city": ["Lisbon", "Porto"]})
    result = tables.filter_by_search(df, ["hotel_name", "city"], "lisbon")
    assert list(result["hotel_name"]) == ["Grand Lisbon"]


def test_filter_by_search_empty_query_returns_everything():
    df = pd.DataFrame({"hotel_name": ["Grand Lisbon", "Ocean View"]})
    result = tables.filter_by_search(df, ["hotel_name"], "")
    assert len(result) == 2


def test_page_count_ceils_and_floors_at_one():
    assert tables.page_count(25, 10) == 3
    assert tables.page_count(0, 10) == 1


def test_paginate_returns_requested_slice_and_page_count():
    df = pd.DataFrame({"x": range(25)})
    page_df, n_pages = tables.paginate(df, page=2, page_size=10)
    assert list(page_df["x"]) == list(range(10, 20))
    assert n_pages == 3


def test_paginate_single_page_when_smaller_than_page_size():
    df = pd.DataFrame({"x": range(5)})
    page_df, n_pages = tables.paginate(df, page=1, page_size=10)
    assert len(page_df) == 5
    assert n_pages == 1


def test_paginate_empty_dataframe_yields_one_empty_page():
    df = pd.DataFrame({"x": []})
    page_df, n_pages = tables.paginate(df, page=1, page_size=10)
    assert len(page_df) == 0
    assert n_pages == 1
