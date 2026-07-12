"""Executive Dashboard — corpus-wide business analytics over existing outputs.

Every chart here aggregates columns P1-P6 already computed (counts, means,
existing event/seasonality/trust-flag rows). No statistical test is re-run.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components import data
from components.charts import aspect_polarity_heatmap, category_distribution_chart, flag_distribution_chart, monthly_line_chart
from components.metrics import format_count, metric_row
from components.theme import configure_page
from prism.config import ASPECT_OVERALL

configure_page("Executive Dashboard")
st.title("Executive Dashboard")

reviews = data.get_reviews()
trust_flags = data.get_trust_flags()
events = data.get_events()
seasonality = data.get_seasonality()
evidence = data.get_evidence()
appendix = data.get_evidence_appendix()

_required = {
    "reviews": reviews,
    "trust_flags": trust_flags,
    "events": events,
    "seasonality": seasonality,
    "evidence": evidence,
}
_missing = [name for name, value in _required.items() if value is None]
if _missing:
    for name in _missing:
        data.missing_artifact_warning(name)
    st.stop()
assert reviews is not None and trust_flags is not None and events is not None
assert seasonality is not None and evidence is not None

metric_row(
    [
        ("Hotels", format_count(reviews["hotel_id"].nunique()), None),
        ("Reviews", format_count(len(reviews)), None),
        ("Flagged hotels", format_count(int((trust_flags["flag"] != "clean").sum())), None),
        ("Hotels with an event", format_count(events[events["aspect"] == ASPECT_OVERALL]["hotel_id"].nunique()), None),
        (
            "Significantly seasonal",
            format_count(
                int(seasonality[(seasonality["aspect"] == ASPECT_OVERALL) & seasonality["significant"]]["hotel_id"].nunique())
            ),
            None,
        ),
    ]
)

st.divider()
monthly_reviews = reviews.dropna(subset=["year_month"])

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Mean rating per month (corpus-wide)**")
    monthly_rating = monthly_reviews.groupby("year_month")["rating"].mean().reset_index()
    st.altair_chart(
        monthly_line_chart(monthly_rating, y_field="rating", y_title="Mean rating", y_domain=[1, 5]),
        width="stretch",
    )
with col2:
    st.markdown("**Review volume per month (corpus-wide)**")
    monthly_volume = monthly_reviews.groupby("year_month").size().reset_index(name="review_count")
    st.altair_chart(
        monthly_line_chart(monthly_volume, y_field="review_count", y_title="Reviews"),
        width="stretch",
    )

col3, col4 = st.columns(2)
with col3:
    st.markdown("**Hotel category distribution**")
    category_counts = reviews.drop_duplicates("hotel_id")["hotel_category"].value_counts().reset_index()
    category_counts.columns = ["hotel_category", "count"]
    st.altair_chart(category_distribution_chart(category_counts), width="stretch")
with col4:
    st.markdown("**Trust flag distribution**")
    flag_counts = trust_flags["flag"].value_counts().reset_index()
    flag_counts.columns = ["flag", "count"]
    st.altair_chart(flag_distribution_chart(flag_counts), width="stretch")

st.markdown("**Aspect × category mean polarity**")
merged = evidence.merge(reviews[["hotel_id", "hotel_category"]].drop_duplicates("hotel_id"), on="hotel_id")
heatmap_df = merged.groupby(["aspect", "hotel_category"], observed=True)["polarity"].mean().reset_index(name="mean_polarity")
st.altair_chart(aspect_polarity_heatmap(heatmap_df), width="stretch")

st.divider()
st.subheader("Leaderboards")
hotel_names = reviews.drop_duplicates("hotel_id").set_index("hotel_id")["hotel_name"]

lb_tabs = st.tabs(["Most improving", "Most seasonal", "Highest credibility", "Most contradictions", "Lowest confidence"])

with lb_tabs[0]:
    improving = events[(events["aspect"] == ASPECT_OVERALL) & (events["direction"] == "up")].sort_values(
        "magnitude", ascending=False
    )
    if improving.empty:
        st.info("No hotels show a significant overall improvement.")
    for _, row in improving.head(10).iterrows():
        st.markdown(f"- **{hotel_names.get(row['hotel_id'], row['hotel_id'])}** — {row['event_type']} at {row['at_month']} (Δ={row['magnitude']:+.3f})")

with lb_tabs[1]:
    seasonal_overall = seasonality[(seasonality["aspect"] == ASPECT_OVERALL) & seasonality["significant"]]
    spreads = seasonal_overall.groupby("hotel_id")["effect"].agg(lambda s: s.max() - s.min()).sort_values(ascending=False)
    if spreads.empty:
        st.info("No hotels show significant overall seasonality.")
    for hotel_id, spread in spreads.head(10).items():
        st.markdown(f"- **{hotel_names.get(hotel_id, hotel_id)}** — spread {spread:.3f}")

with lb_tabs[2]:
    trustworthy = (
        trust_flags[trust_flags["flag"] == "clean"]
        .assign(gap_abs=lambda d: d["rating_gap_signed"].abs())
        .sort_values("gap_abs")
    )
    if trustworthy.empty:
        st.info("No hotels are flagged clean.")
    for _, row in trustworthy.head(10).iterrows():
        st.markdown(f"- **{hotel_names.get(row['hotel_id'], row['hotel_id'])}** — gap {row['rating_gap_signed']:+.3f}")

with lb_tabs[3]:
    if appendix is None:
        data.missing_artifact_warning("evidence_appendix")
    else:
        contradiction_counts: dict[str, int] = {}
        for profile_block in appendix.values():
            for hotel_id, hotel_block in profile_block.get("hotels", {}).items():
                contradiction_counts[hotel_id] = contradiction_counts.get(hotel_id, 0) + len(hotel_block.get("contradiction_notes", []))
        top_contradictions = pd.Series(contradiction_counts, dtype="int64").sort_values(ascending=False)
        if top_contradictions.empty or top_contradictions.iloc[0] == 0:
            st.info("No contradictions recorded for any hotel.")
        else:
            for hotel_id, count in top_contradictions[top_contradictions > 0].head(10).items():
                st.markdown(f"- **{hotel_names.get(hotel_id, hotel_id)}** — {count} contradiction note(s)")

with lb_tabs[4]:
    if appendix is None:
        data.missing_artifact_warning("evidence_appendix")
    else:
        low_confidence_counts: dict[str, int] = {}
        for profile_block in appendix.values():
            for hotel_id, hotel_block in profile_block.get("hotels", {}).items():
                if hotel_block.get("confidence") == "low":
                    low_confidence_counts[hotel_id] = low_confidence_counts.get(hotel_id, 0) + 1
        lowest = pd.Series(low_confidence_counts, dtype="int64").sort_values(ascending=False)
        if lowest.empty:
            st.info("No hotel was ever flagged low-confidence.")
        for hotel_id, count in lowest.head(10).items():
            st.markdown(f"- **{hotel_names.get(hotel_id, hotel_id)}** — flagged low-confidence {count}×")
