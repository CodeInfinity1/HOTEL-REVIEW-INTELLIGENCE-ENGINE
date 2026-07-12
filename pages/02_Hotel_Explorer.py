"""Hotel Explorer — the flagship page: one hotel's full autopsy across
evidence, beliefs, credibility, seasonality, and narratives.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from components import data
from components.cards import narrative_card
from components.charts import aspect_confidence_chart, belief_timeline_chart, monthly_line_chart, seasonality_chart
from components.metrics import format_count, format_count_of, format_stars, metric_row
from components.tables import render_table
from components.theme import configure_page
from prism.config import ASPECT_OVERALL

configure_page("Hotel Explorer")
st.title("Hotel Explorer")

_hotel_index = data.get_hotel_index()
if not _hotel_index:  # None (missing artifact) or {} (reviews.parquet has 0 rows)
    data.missing_artifact_warning("reviews")
    st.stop()
# Rebind to a freshly, non-Optional-annotated name: mypy doesn't propagate an
# outer assert/if narrowing into a lambda's closure, so the format_func below
# would otherwise see _hotel_index's declared (Optional) type, not its
# narrowed one.
hotel_index: dict[str, dict[str, Any]] = _hotel_index

hotel_id = st.selectbox(
    "Hotel",
    options=sorted(hotel_index),
    format_func=lambda hid: f"{hotel_index[hid]['hotel_name']} ({hid})",
)
info = hotel_index[hotel_id]

reviews = data.get_reviews()
hotel_reviews = reviews[reviews["hotel_id"] == hotel_id] if reviews is not None else None
evidence = data.get_evidence()
hotel_evidence = evidence[evidence["hotel_id"] == hotel_id] if evidence is not None else None

metric_row(
    [
        ("Hotel", info["hotel_name"], None),
        ("Category", info["hotel_category"], None),
        ("City", info["city"], None),
        ("Reviews", format_count_of(hotel_reviews), None),
        (
            "Avg. rating",
            format_stars(hotel_reviews["rating"].mean()) if hotel_reviews is not None else "—",
            None,
        ),
    ]
)

tabs = st.tabs(["Overview", "Evidence", "Beliefs", "Narratives", "Credibility", "Seasonality", "Timeline"])

with tabs[0]:
    if hotel_evidence is None:
        data.missing_artifact_warning("evidence")
    elif hotel_evidence.empty:
        st.info("No evidence rows for this hotel.")
    else:
        by_aspect = hotel_evidence.groupby("aspect", observed=True)["polarity"].sum().sort_values()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Strengths** (most positive evidence)")
            for aspect, total in by_aspect[by_aspect > 0].sort_values(ascending=False).head(5).items():
                st.markdown(f"- {aspect} (+{int(total)})")
        with col2:
            st.markdown("**Weaknesses** (most negative evidence)")
            for aspect, total in by_aspect[by_aspect < 0].head(5).items():
                st.markdown(f"- {aspect} ({int(total)})")

with tabs[1]:
    if hotel_evidence is None:
        data.missing_artifact_warning("evidence")
    else:
        evidence_table = hotel_evidence[
            ["aspect", "polarity", "review_date", "verified", "cred_weight", "sentence_text"]
        ].sort_values("review_date", ascending=False)
        with st.expander(f"Supporting evidence ({len(evidence_table)} rows)", expanded=False):
            render_table(evidence_table, key="evidence_table", search_columns=["aspect", "sentence_text"])

with tabs[2]:
    beliefs = data.get_beliefs()
    if beliefs is None:
        data.missing_artifact_warning("beliefs")
    else:
        hotel_beliefs = beliefs[beliefs["hotel_id"] == hotel_id]
        realized = hotel_beliefs.dropna(subset=["post_mean"])
        latest_month = data.latest_realized_month(hotel_beliefs)
        if latest_month is None:
            st.info("No belief data for this hotel.")
        else:
            latest = realized[(realized["year_month"] == latest_month) & (realized["aspect"] != ASPECT_OVERALL)]
            st.altair_chart(aspect_confidence_chart(latest), width="stretch")
            overall = realized[realized["aspect"] == ASPECT_OVERALL]
            st.altair_chart(belief_timeline_chart(overall), width="stretch")

with tabs[3]:
    narratives = data.get_narratives()
    appendix = data.get_evidence_appendix()
    if narratives is None:
        data.missing_artifact_warning("narratives")
    else:
        hotel_narratives = [card for card in narratives if card["hotel_id"] == hotel_id]
        if not hotel_narratives:
            st.info("No narrative cards reference this hotel (only top-5 profile matches get one).")
        for card in hotel_narratives:
            confidence = None
            if appendix is not None:
                confidence = data.appendix_entry(appendix, card["profile_id"], hotel_id).get("confidence")
            narrative_card(card, confidence=confidence)

with tabs[4]:
    trust_flags = data.get_trust_flags()
    if trust_flags is None:
        data.missing_artifact_warning("trust_flags")
    else:
        row = trust_flags[trust_flags["hotel_id"] == hotel_id]
        if row.empty:
            st.info("No credibility row for this hotel.")
        else:
            flag = row.iloc[0]
            badge = {"inflated": "🔺 Inflated", "deflated": "🔻 Deflated", "clean": "✅ Clean"}[flag["flag"]]
            metric_row(
                [
                    ("Trust flag", badge, None),
                    ("Rating gap (unverified − verified)", f"{flag['rating_gap_signed']:+.3f}", None),
                    ("p-value", f"{flag['p_value']:.3f}" if pd.notna(flag["p_value"]) else "untested", None),
                    ("Verified reviews", format_count(int(flag["n_verified"])), None),
                    ("Unverified reviews", format_count(int(flag["n_unverified"])), None),
                ]
            )

with tabs[5]:
    seasonality = data.get_seasonality()
    if seasonality is None:
        data.missing_artifact_warning("seasonality")
    else:
        hotel_seasonality = seasonality[(seasonality["hotel_id"] == hotel_id) & (seasonality["aspect"] == ASPECT_OVERALL)]
        if hotel_seasonality.empty:
            st.info("This hotel has no significant/testable overall seasonality.")
        else:
            st.altair_chart(seasonality_chart(hotel_seasonality), width="stretch")

with tabs[6]:
    events = data.get_events()
    if hotel_reviews is None:
        data.missing_artifact_warning("reviews")
    elif events is None:
        data.missing_artifact_warning("events")
    else:
        monthly = hotel_reviews.dropna(subset=["year_month"]).groupby("year_month")["rating"].mean().reset_index()
        st.altair_chart(monthly_line_chart(monthly, y_field="rating", y_title="Mean rating", y_domain=[1, 5]), width="stretch")
        hotel_events = events[(events["hotel_id"] == hotel_id) & (events["aspect"] == ASPECT_OVERALL)]
        for _, event in hotel_events.iterrows():
            arrow = "📈" if event["direction"] == "up" else "📉"
            st.caption(f"{arrow} {event['event_type']} at {event['at_month']} (p={event['p_value']:.3f})")
