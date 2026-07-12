"""Altair chart factories. Every function takes an already-filtered DataFrame
and returns a chart -- no filtering, grouping-for-analysis, or statistics
happen here; that would duplicate P4-P6's own computation. Grouping purely
for chart *display* (e.g. counting rows per category) is fine and lives in
the calling page, not here.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

from components.theme import COLOR_NEGATIVE, COLOR_NEUTRAL, COLOR_POSITIVE, COLOR_PRIMARY


def monthly_line_chart(
    df: pd.DataFrame, *, y_field: str, y_title: str, y_domain: list[float] | None = None
) -> alt.Chart:
    """A month-on-x-axis line chart for any already-aggregated numeric column.

    Used for both the rating trend (Hotel Explorer, Executive Dashboard) and
    the review-volume trend (Executive Dashboard) -- same shape, different
    column -- so one parameterized factory replaces two near-duplicates.
    `df` needs `year_month` and `y_field`.
    """
    y_scale = alt.Scale(domain=y_domain) if y_domain else alt.Undefined
    return (
        alt.Chart(df)
        .mark_line(point=True, color=COLOR_PRIMARY)
        .encode(
            x=alt.X("year_month:O", title="Month"),
            y=alt.Y(f"{y_field}:Q", title=y_title, scale=y_scale),
            tooltip=["year_month", y_field],
        )
    )


def belief_timeline_chart(df: pd.DataFrame) -> alt.LayerChart:
    """Decayed belief posterior mean with its credible-interval band.

    `df` needs `year_month`, `post_mean`, `ci_low`, `ci_high`.
    """
    band = (
        alt.Chart(df)
        .mark_area(opacity=0.15, color=COLOR_PRIMARY)
        .encode(x="year_month:O", y="ci_low:Q", y2="ci_high:Q")
    )
    line = (
        alt.Chart(df)
        .mark_line(point=True, color=COLOR_PRIMARY)
        .encode(
            x=alt.X("year_month:O", title="Month"),
            y=alt.Y("post_mean:Q", title="Belief (posterior mean)", scale=alt.Scale(domain=[0, 1])),
            tooltip=["year_month", "post_mean", "ci_low", "ci_high"],
        )
    )
    return band + line


def aspect_confidence_chart(df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar of belief `post_mean` per aspect. `df` needs `aspect`, `post_mean`."""
    return (
        alt.Chart(df)
        .mark_bar(color=COLOR_PRIMARY)
        .encode(
            y=alt.Y("aspect:N", sort="-x", title=None),
            x=alt.X("post_mean:Q", title="Belief (posterior mean)", scale=alt.Scale(domain=[0, 1])),
            tooltip=["aspect", "post_mean"],
        )
    )


def seasonality_chart(df: pd.DataFrame) -> alt.Chart:
    """Month-of-year effect bars, colored by statistical significance.

    `df` needs `month_of_year`, `effect`, `significant`.
    """
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("month_of_year:O", title="Month"),
            y=alt.Y("effect:Q", title="Seasonal effect"),
            color=alt.Color(
                "significant:N",
                scale=alt.Scale(domain=[True, False], range=[COLOR_PRIMARY, COLOR_NEUTRAL]),
                title="Significant",
            ),
            tooltip=["month_of_year", "effect", "significant"],
        )
    )


def category_distribution_chart(df: pd.DataFrame) -> alt.Chart:
    """Bar of a pre-counted categorical column. `df` needs `hotel_category`, `count`."""
    return (
        alt.Chart(df)
        .mark_bar(color=COLOR_PRIMARY)
        .encode(
            y=alt.Y("hotel_category:N", sort="-x", title=None),
            x=alt.X("count:Q", title="Hotels"),
            tooltip=["hotel_category", "count"],
        )
    )


def flag_distribution_chart(df: pd.DataFrame) -> alt.Chart:
    """Bar of pre-counted trust flags. `df` needs `flag`, `count`."""
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("flag:N", sort="-x", title=None),
            x=alt.X("count:Q", title="Hotels"),
            color=alt.Color(
                "flag:N",
                scale=alt.Scale(
                    domain=["inflated", "deflated", "clean"],
                    range=[COLOR_NEGATIVE, COLOR_NEGATIVE, COLOR_POSITIVE],
                ),
                legend=None,
            ),
            tooltip=["flag", "count"],
        )
    )


def aspect_polarity_heatmap(df: pd.DataFrame) -> alt.Chart:
    """Aspect x hotel-category mean-polarity heatmap.

    `df` needs `aspect`, `hotel_category`, `mean_polarity` (already averaged).
    """
    return (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("hotel_category:N", title=None),
            y=alt.Y("aspect:N", title=None),
            color=alt.Color(
                "mean_polarity:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                title="Mean polarity",
            ),
            tooltip=["aspect", "hotel_category", "mean_polarity"],
        )
    )
