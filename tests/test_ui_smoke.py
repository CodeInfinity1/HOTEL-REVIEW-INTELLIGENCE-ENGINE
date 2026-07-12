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
