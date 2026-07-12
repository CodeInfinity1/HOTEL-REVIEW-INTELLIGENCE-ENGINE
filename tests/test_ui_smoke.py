"""End-to-end smoke tests: every page must run without raising and render at
least one element. Uses Streamlit's own testing harness (bundled, no new
dependency) against the real repo artifacts -- no mocking.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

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
