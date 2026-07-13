"""Shared page chrome: st.set_page_config, color tokens, minimal CSS.

Every page calls `configure_page(...)` as its first Streamlit call (Streamlit
requires set_page_config to run first, once per page script).
"""
from __future__ import annotations

import streamlit as st

from prism.config import CONFIDENCE_HIGH, CONFIDENCE_LOW, CONFIDENCE_MEDIUM

APP_TITLE = "PRISM — Hotel Review Intelligence Engine"
APP_ICON = None

COLOR_PRIMARY = "#2563EB"
COLOR_POSITIVE = "#16A34A"
COLOR_WARNING = "#D97706"
COLOR_NEGATIVE = "#DC2626"
COLOR_NEUTRAL = "#6B7280"

_CONFIDENCE_COLORS = {
    CONFIDENCE_HIGH: COLOR_POSITIVE,
    CONFIDENCE_MEDIUM: COLOR_WARNING,
    CONFIDENCE_LOW: COLOR_NEGATIVE,
}

_CSS = """
<style>
[data-testid="stMetric"] {
    background-color: rgba(37, 99, 235, 0.05);
    border: 1px solid rgba(49, 51, 63, 0.1);
    border-radius: 0.5rem;
    padding: 0.75rem 1rem;
}
div[data-testid="stExpander"] details summary p {
    font-weight: 600;
}
</style>
"""


def configure_page(title: str, icon: str | None = APP_ICON) -> None:
    """Set page metadata + inject the shared CSS. Call first, once per page."""
    st.set_page_config(page_title=f"{title} · PRISM", page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)


def confidence_color(level: str) -> str:
    """Map a confidence badge ('high'/'medium'/'low') to a display color."""
    return _CONFIDENCE_COLORS.get(level, COLOR_NEUTRAL)


def confidence_badge_html(confidence: str) -> str:
    """A color-coded confidence label, for `st.markdown(..., unsafe_allow_html=True)`."""
    return f"<span style='color:{confidence_color(confidence)}; font-weight:600'>{confidence.title()}</span>"
