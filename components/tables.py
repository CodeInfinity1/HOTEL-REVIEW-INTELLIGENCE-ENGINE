"""Search/sort/paginate/download helpers over already-loaded DataFrames.

`filter_by_search` and `paginate` are pure and unit-tested directly.
`render_table` and `download_json_button` compose them with Streamlit widgets
and are covered by the page-level AppTest smoke tests instead.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st


def filter_by_search(df: pd.DataFrame, columns: list[str], query: str) -> pd.DataFrame:
    """Rows where any of `columns` case-insensitively contains `query`."""
    if not query:
        return df
    mask = pd.Series(False, index=df.index)
    for col in columns:
        mask |= df[col].astype(str).str.contains(query, case=False, na=False, regex=False)
    return df[mask]


def page_count(total_rows: int, page_size: int) -> int:
    """Total pages needed for `total_rows` at `page_size` rows per page (min 1)."""
    return max(1, -(-total_rows // page_size))  # ceil division


def paginate(df: pd.DataFrame, page: int, page_size: int) -> tuple[pd.DataFrame, int]:
    """The `page`-th (1-indexed) `page_size`-row slice, and the total page count."""
    n_pages = page_count(len(df), page_size)
    start = (page - 1) * page_size
    return df.iloc[start : start + page_size], n_pages


def render_table(df: pd.DataFrame, *, key: str, page_size: int = 20) -> None:
    """A dataframe with sorting (native to st.dataframe) and pagination."""
    total = len(df)
    n_pages = page_count(total, page_size)
    page = st.number_input("Page", min_value=1, max_value=n_pages, value=1, key=f"{key}_page") if n_pages > 1 else 1
    page_df, _ = paginate(df, page, page_size)
    st.dataframe(page_df, width="stretch", hide_index=True, key=f"{key}_df")
    st.caption(f"{total:,} row{'s' if total != 1 else ''} · page {page}/{n_pages}")


def download_json_button(label: str, payload: object, file_name: str, key: str) -> None:
    """A download button serializing `payload` as pretty-printed JSON."""
    st.download_button(
        label,
        data=json.dumps(payload, indent=2),
        file_name=file_name,
        mime="application/json",
        key=key,
    )
