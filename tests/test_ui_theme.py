"""Tests for components.theme's pure helpers (no Streamlit runtime needed)."""
from __future__ import annotations

from components import theme


def test_confidence_color_known_levels():
    assert theme.confidence_color("high") == theme.COLOR_POSITIVE
    assert theme.confidence_color("medium") == theme.COLOR_WARNING
    assert theme.confidence_color("low") == theme.COLOR_NEGATIVE


def test_confidence_color_unknown_level_falls_back_to_neutral():
    assert theme.confidence_color("unknown") == theme.COLOR_NEUTRAL


def test_confidence_badge_html_includes_color_and_title_cased_label():
    badge = theme.confidence_badge_html("high")
    assert theme.COLOR_POSITIVE in badge
    assert "High" in badge
