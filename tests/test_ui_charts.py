"""Tests for components.charts. Assert the returned object is a valid Altair
chart with the expected encodings -- not pixel output, which Altair itself
doesn't render (it emits a Vega-Lite spec)."""
from __future__ import annotations

import altair as alt
import pandas as pd

from components import charts


def test_monthly_line_chart_encodes_month_and_given_field():
    df = pd.DataFrame({"year_month": ["2024-01", "2024-02"], "rating": [4.1, 4.3]})
    chart = charts.monthly_line_chart(df, y_field="rating", y_title="Mean rating")
    assert isinstance(chart, alt.Chart)
    spec = chart.to_dict()
    assert spec["encoding"]["x"]["field"] == "year_month"
    assert spec["encoding"]["y"]["field"] == "rating"
    assert spec["encoding"]["y"]["title"] == "Mean rating"


def test_monthly_line_chart_applies_optional_y_domain():
    df = pd.DataFrame({"year_month": ["2024-01"], "rating": [4.1]})
    chart = charts.monthly_line_chart(df, y_field="rating", y_title="Mean rating", y_domain=[1, 5])
    spec = chart.to_dict()
    assert spec["encoding"]["y"]["scale"]["domain"] == [1, 5]


def test_belief_timeline_chart_is_layered_with_band_and_line():
    df = pd.DataFrame(
        {
            "year_month": ["2024-01", "2024-02"],
            "post_mean": [0.6, 0.65],
            "ci_low": [0.5, 0.55],
            "ci_high": [0.7, 0.75],
        }
    )
    chart = charts.belief_timeline_chart(df)
    assert isinstance(chart, alt.LayerChart)


def test_aspect_confidence_chart_encodes_aspect_and_post_mean():
    df = pd.DataFrame({"aspect": ["cleanliness", "wifi_work"], "post_mean": [0.7, 0.4]})
    chart = charts.aspect_confidence_chart(df)
    spec = chart.to_dict()
    assert spec["encoding"]["y"]["field"] == "aspect"
    assert spec["encoding"]["x"]["field"] == "post_mean"


def test_seasonality_chart_colors_by_significance():
    df = pd.DataFrame(
        {"month_of_year": [1, 2], "effect": [-0.3, 0.4], "significant": [True, True]}
    )
    chart = charts.seasonality_chart(df)
    spec = chart.to_dict()
    assert spec["encoding"]["color"]["field"] == "significant"


def test_category_distribution_chart_encodes_counts():
    df = pd.DataFrame({"hotel_category": ["3-star", "4-star"], "count": [40, 50]})
    chart = charts.category_distribution_chart(df)
    spec = chart.to_dict()
    assert spec["encoding"]["x"]["field"] == "count"


def test_aspect_polarity_heatmap_encodes_three_fields():
    df = pd.DataFrame(
        {
            "aspect": ["cleanliness", "cleanliness"],
            "hotel_category": ["3-star", "4-star"],
            "mean_polarity": [0.2, 0.5],
        }
    )
    chart = charts.aspect_polarity_heatmap(df)
    spec = chart.to_dict()
    fields = {spec["encoding"]["x"]["field"], spec["encoding"]["y"]["field"], spec["encoding"]["color"]["field"]}
    assert fields == {"aspect", "hotel_category", "mean_polarity"}
