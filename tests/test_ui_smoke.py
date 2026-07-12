"""End-to-end smoke tests: every page must run without raising and render at
least one element. Uses Streamlit's own testing harness (bundled, no new
dependency) against the real repo artifacts -- no mocking.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from components import data
from prism import config

_PAGES_DIR = Path(__file__).resolve().parent.parent / "pages"


def test_home_page_loads_without_exception():
    at = AppTest.from_file(str(_PAGES_DIR / "01_Home.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1


def test_hotel_explorer_page_loads_without_exception():
    at = AppTest.from_file(str(_PAGES_DIR / "02_Hotel_Explorer.py"), default_timeout=30)
    at.run()
    assert not at.exception
    # Click through every tab -- each has a distinct render path (Beliefs'
    # forecast-row handling caught a real bug during review that a
    # single-tab smoke test would have missed).
    for tab in at.tabs:
        tab.run()
        assert not at.exception


def test_profile_recommendations_page_loads_without_exception():
    at = AppTest.from_file(str(_PAGES_DIR / "03_Profile_Recommendations.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_narrative_cards_page_loads_without_exception():
    at = AppTest.from_file(str(_PAGES_DIR / "04_Narrative_Cards.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_executive_dashboard_page_loads_without_exception():
    at = AppTest.from_file(str(_PAGES_DIR / "05_Executive_Dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception
    for tab in at.tabs:
        tab.run()
        assert not at.exception


def test_hotel_explorer_handles_zero_row_reviews_without_crashing(monkeypatch, tmp_path):
    """A reviews.parquet that exists but has 0 rows makes get_hotel_index()
    return {} (falsy, not None) -- an earlier `is None` check let this reach
    st.selectbox(options=[]), which resolves to hotel_id=None and crashed on
    hotel_index[None]. Found during the final review; fixed to `if not
    _hotel_index`."""
    empty_reviews = pd.DataFrame(
        columns=["hotel_id", "hotel_name", "hotel_category", "city", "rating", "review_date", "year_month", "review_text", "verified", "traveler_type"]
    )
    empty_path = tmp_path / "reviews.parquet"
    empty_reviews.to_parquet(empty_path)
    monkeypatch.setattr(config, "REVIEWS_PARQUET_PATH", empty_path)
    data.get_reviews.clear()
    data.get_hotel_index.clear()
    at = AppTest.from_file(str(_PAGES_DIR / "02_Hotel_Explorer.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_profile_recommendations_handles_empty_recommendations_without_crashing(monkeypatch, tmp_path):
    """recommendations.json = [] is valid JSON, parses fine, but leaves
    recs_by_profile empty -- st.selectbox(options=[]) resolves to
    profile_id=None, and recs_by_profile[None] crashed before the `is None`
    check was widened to `not recommendations`."""
    empty_path = tmp_path / "recommendations.json"
    empty_path.write_text("[]")
    monkeypatch.setattr(config, "RECOMMENDATIONS_JSON_PATH", empty_path)
    data.get_recommendations.clear()
    at = AppTest.from_file(str(_PAGES_DIR / "03_Profile_Recommendations.py"), default_timeout=30)
    at.run()
    assert not at.exception
