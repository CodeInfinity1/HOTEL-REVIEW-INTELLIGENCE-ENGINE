"""Home — project overview, pipeline visualization, dataset/repo statistics."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from components import data
from components.metrics import format_count, metric_row
from components.theme import configure_page

configure_page("Home")

st.title("🏨 PRISM — Hotel Review Intelligence Engine")
st.caption(
    "Personalized Review Intelligence with Statistical Meaning — a live, "
    "credibility-weighted belief per hotel, not a single star rating."
)

pipeline_png = Path(__file__).resolve().parent.parent / "assets" / "pipeline.png"
if pipeline_png.exists():
    st.image(str(pipeline_png), caption="P1 → P7 batch pipeline, P8 (this UI) renders the result", width="stretch")

st.divider()
st.subheader("Dataset statistics")

reviews = data.get_reviews()
evidence = data.get_evidence()
beliefs = data.get_beliefs()
profiles = data.get_profiles_parsed()
recommendations = data.get_recommendations()
narratives = data.get_narratives()

if reviews is None:
    st.warning(f"Reviews not found. Run `{data.artifact_hint('reviews')}` to generate this artifact.")
else:
    metric_row(
        [
            ("Hotels", format_count(reviews["hotel_id"].nunique()), None),
            ("Reviews", format_count(len(reviews)), None),
            ("Cities", format_count(reviews["city"].nunique()), None),
        ]
    )

metric_row(
    [
        ("Evidence rows", format_count(len(evidence)) if evidence is not None else "—", None),
        ("Belief series rows", format_count(len(beliefs)) if beliefs is not None else "—", None),
        ("Profiles", format_count(len(profiles)) if profiles is not None else "—", None),
        ("Recommendations", format_count(len(recommendations)) if recommendations is not None else "—", None),
        ("Narrative cards", format_count(len(narratives)) if narratives is not None else "—", None),
    ]
)

st.divider()
st.subheader("Completed phases")
trust_flags = data.get_trust_flags()
classifier_metrics = data.get_classifier_metrics()
phases = [
    ("P1", "Data Foundation & Forensic Oracle", reviews is not None),
    ("P2", "Evidence Layer & Evidence Store", evidence is not None),
    ("P3", "General Classifier & Eval Harness", classifier_metrics is not None),
    ("P4", "Credibility Layer", trust_flags is not None),
    ("P5", "Belief Engine", beliefs is not None),
    ("P6", "Personalization & Decision Engine", recommendations is not None),
    ("P7", "Narrative Layer & Citation Verifier", narratives is not None),
]
for code, name, ready in phases:
    st.markdown(f"{'✅' if ready else '⏳'} **{code}** — {name}")

repo_stats = data.get_repo_stats()
with st.sidebar:
    st.markdown("### Repository status")
    st.markdown("\n".join(f"{'✔' if ready else '○'} {code}" for code, _, ready in phases))
    st.metric("Pipeline ready", "Yes" if all(ready for *_, ready in phases) else "Partial")
    st.metric("Test count", format_count(repo_stats["test_count"]))
    st.metric("Repository version", repo_stats["version"])
