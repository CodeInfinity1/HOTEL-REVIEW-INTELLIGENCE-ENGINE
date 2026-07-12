"""Profile Recommendations — top-5 hotels per traveler profile, as cards."""
from __future__ import annotations

import streamlit as st

from components import data
from components.cards import recommendation_card
from components.tables import download_json_button
from components.theme import configure_page

configure_page("Profile Recommendations")
st.title("Personalized Recommendations")

profile_index = data.get_profile_index()
recommendations = data.get_recommendations()
appendix = data.get_evidence_appendix()

if profile_index is None:
    data.missing_artifact_warning("profiles_parsed")
    st.stop()
if not recommendations:  # None (missing artifact) or [] (a rebuilt-but-empty run)
    data.missing_artifact_warning("recommendations")
    st.stop()
if appendix is None:
    data.missing_artifact_warning("evidence_appendix")
    st.stop()

recs_by_profile = {rec["profile_id"]: rec for rec in recommendations}
profile_id = st.selectbox(
    "Traveler profile",
    options=sorted(recs_by_profile),
    format_func=lambda pid: f"{pid} — {recs_by_profile[pid]['archetype']}",
)

rec = recs_by_profile[profile_id]
spec = profile_index.get(profile_id)

st.markdown(f"**Archetype:** {rec['archetype']}")
st.markdown(f"**Desired dimensions:** {', '.join(rec['desired_dims'])}")
if spec is not None and spec.hard_constraints:
    st.markdown(f"**Hard constraints:** {', '.join(spec.hard_constraints)}")
with st.expander("Full profile description"):
    st.write(spec.source_text if spec is not None else "—")

st.divider()
st.subheader("Top 5 hotels")

profile_appendix = appendix.get(profile_id, {"hotels": {}, "exclusions": []})
narratives = data.get_narratives() or []
narratives_by_hotel = {c["hotel_id"]: c for c in narratives if c["profile_id"] == profile_id}

for hotel in rec["top_hotels"]:
    recommendation_card(
        hotel_name=hotel["hotel_name"],
        rank=hotel["rank"],
        score=hotel["score"],
        appendix_entry=data.appendix_entry(appendix, profile_id, hotel["hotel_id"]),
        narrative=narratives_by_hotel.get(hotel["hotel_id"]),
    )

if profile_appendix["exclusions"]:
    with st.expander(f"Excluded hotels ({len(profile_appendix['exclusions'])})"):
        for exclusion in profile_appendix["exclusions"]:
            st.caption(f"{exclusion['hotel_id']}: {exclusion['reason']}")

st.divider()
download_json_button("Download recommendations.json", recommendations, "recommendations.json", key="dl_recs")
download_json_button("Download evidence_appendix.json", appendix, "evidence_appendix.json", key="dl_appendix")
