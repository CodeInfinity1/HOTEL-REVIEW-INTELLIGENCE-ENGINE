"""Tests for components.cards's pure helper. The two `st.container`-based
render functions are covered by AppTest smoke tests (test_ui_smoke.py),
since their job is Streamlit layout, not computable logic."""
from __future__ import annotations

from components import cards


def test_verification_badge_true_reads_verified():
    assert "Verified" in cards.verification_badge(True)


def test_verification_badge_false_reads_unverified():
    assert "Unverified" in cards.verification_badge(False)


def test_top_strengths_excludes_negative_contributions():
    """A hotel's best-ranked fit_component can be negative (docs/interfaces.md:
    weight * (post_mean - LAMBDA * ci_width)) -- it must never be labeled a
    'strength'. Not observed in the shipped corpus (verified during review),
    but the guard is real logic, not a hypothetical."""
    fit = {"safety": -0.05, "location": -0.2}
    assert cards.top_strengths(fit) == []


def test_top_strengths_returns_top_n_positive_descending():
    fit = {"safety": 0.1, "location": 0.3, "culture": 0.2, "food": -0.1}
    assert cards.top_strengths(fit, n=2) == [("location", 0.3), ("culture", 0.2)]
