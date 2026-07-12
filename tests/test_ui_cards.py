"""Tests for components.cards's pure helper. The two `st.container`-based
render functions are covered by AppTest smoke tests (test_ui_smoke.py),
since their job is Streamlit layout, not computable logic."""
from __future__ import annotations

from components import cards


def test_verification_badge_true_reads_verified():
    assert "Verified" in cards.verification_badge(True)


def test_verification_badge_false_reads_unverified():
    assert "Unverified" in cards.verification_badge(False)
