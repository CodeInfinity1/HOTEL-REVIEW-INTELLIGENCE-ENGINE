"""Narrative Cards — every generated, verified recommendation card, filterable."""
from __future__ import annotations

import streamlit as st

from components import data
from components.cards import narrative_card
from components.tables import download_json_button
from components.theme import configure_page

configure_page("Narrative Cards")
st.title("Narrative Cards")

narratives = data.get_narratives()
if narratives is None:
    data.missing_artifact_warning("narratives")
    st.stop()

appendix = data.get_evidence_appendix()
all_aspects = sorted({claim["aspect"] for card in narratives for claim in card["claims"]})

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    hotel_filter = st.selectbox("Hotel", ["All"] + sorted({c["hotel_id"] for c in narratives}))
with col2:
    profile_filter = st.selectbox("Profile", ["All"] + sorted({c["profile_id"] for c in narratives}))
with col3:
    aspect_filter = st.selectbox("Aspect", ["All"] + all_aspects)
with col4:
    generator_filter = st.selectbox("Generator", ["All", "llm", "fallback"])
with col5:
    verified_filter = st.selectbox("Verification", ["All", "Verified", "Unverified"])

def _matches(card: dict) -> bool:
    if hotel_filter != "All" and card["hotel_id"] != hotel_filter:
        return False
    if profile_filter != "All" and card["profile_id"] != profile_filter:
        return False
    if aspect_filter != "All" and not any(claim["aspect"] == aspect_filter for claim in card["claims"]):
        return False
    if generator_filter != "All" and card["generator"] != generator_filter:
        return False
    if verified_filter != "All" and card["verified"] != (verified_filter == "Verified"):
        return False
    return True


filtered = [c for c in narratives if _matches(c)]

st.caption(f"{len(filtered)} of {len(narratives)} cards match these filters.")

for card in filtered[:50]:
    confidence = None
    if appendix is not None:
        confidence = data.appendix_entry(appendix, card["profile_id"], card["hotel_id"]).get("confidence")
    narrative_card(card, confidence=confidence)
if len(filtered) > 50:
    st.caption(f"Showing the first 50 of {len(filtered)} matching cards — narrow the filters to see others.")

st.divider()
download_json_button("Download narratives.json", narratives, "narratives.json", key="dl_narratives")
