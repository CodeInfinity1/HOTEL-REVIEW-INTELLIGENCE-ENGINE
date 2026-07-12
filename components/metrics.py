"""Metric-row layout and value-formatting helpers shared by every page."""
from __future__ import annotations

from typing import Sequence, Sized

import pandas as pd
import streamlit as st


def format_count(n: int | None) -> str:
    """`50000` -> `"50,000"`; `None` -> `"—"`."""
    if n is None:
        return "—"
    return f"{n:,}"


def format_count_of(seq: Sized | None) -> str:
    """`format_count(len(seq))`, guarding the `None`-collection case too."""
    return format_count(len(seq) if seq is not None else None)


def format_stars(mean: float | None) -> str:
    """`4.3678` -> `"4.37 ★"`; `None`/NaN/`pd.NA` -> `"—"`."""
    if pd.isna(mean):
        return "—"
    return f"{mean:.2f} ★"


def format_percent(fraction: float | None) -> str:
    """`0.792` -> `"79.2%"`; `None`/NaN/`pd.NA` -> `"—"`."""
    if pd.isna(fraction):
        return "—"
    return f"{float(fraction) * 100:.1f}%"


def metric_row(items: Sequence[tuple[str, str, str | None]]) -> None:
    """Render `items` (label, value, optional delta) as an equal-width row."""
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.metric(label, value, delta)
