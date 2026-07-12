"""Home — project overview, pipeline visualization, dataset/repo statistics."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from components import data
from components.metrics import format_count, format_count_of, metric_row
from components.theme import configure_page

configure_page("Home")

st.title("PRISM — Hotel Review Intelligence Engine")
st.caption(
    "Personalized Review Intelligence with Statistical Meaning — a live, "
    "credibility-weighted belief per hotel, not a single star rating."
)

pipeline_png = Path(__file__).resolve().parent.parent / "assets" / "pipeline.png"
if pipeline_png.exists():
    st.image(str(pipeline_png), caption="End-to-end pipeline: data ingestion through the interactive UI you're viewing now", width="stretch")

st.divider()
st.subheader("Dataset statistics")

reviews = data.get_reviews()
evidence = data.get_evidence()
beliefs = data.get_beliefs()
profiles = data.get_profiles_parsed()
recommendations = data.get_recommendations()
narratives = data.get_narratives()

_artifacts = {
    "reviews": reviews,
    "evidence": evidence,
    "beliefs": beliefs,
    "profiles_parsed": profiles,
    "recommendations": recommendations,
    "narratives": narratives,
}
for artifact_name, value in _artifacts.items():
    if value is None:
        data.missing_artifact_warning(artifact_name)

if reviews is not None:
    metric_row(
        [
            ("Hotels", format_count(reviews["hotel_id"].nunique()), None),
            ("Reviews", format_count(len(reviews)), None),
            ("Cities", format_count(reviews["city"].nunique()), None),
        ]
    )

metric_row(
    [
        ("Evidence rows", format_count_of(evidence), None),
        ("Belief series rows", format_count_of(beliefs), None),
        ("Profiles", format_count_of(profiles), None),
        ("Recommendations", format_count_of(recommendations), None),
        ("Narrative cards", format_count_of(narratives), None),
    ]
)

trust_flags = data.get_trust_flags()
classifier_metrics = data.get_classifier_metrics()
pipeline_ready = all(
    artifact is not None
    for artifact in (reviews, evidence, classifier_metrics, trust_flags, beliefs, recommendations, narratives)
)

repo_stats = data.get_repo_stats()
with st.sidebar:
    st.markdown("### Repository status")
    st.metric("Pipeline ready", "Yes" if pipeline_ready else "Partial")
    st.metric("Test count", format_count(repo_stats["test_count"]))
    st.metric("Repository version", repo_stats["version"])
