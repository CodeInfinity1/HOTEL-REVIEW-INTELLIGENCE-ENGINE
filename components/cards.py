"""Card renderers for the Recommendations and Narrative Cards pages.

Every field displayed here already exists on `outputs/recommendations.json`,
`outputs/evidence_appendix.json`, or `data/cache/narratives.json` -- these
functions only lay the fields out, never derive a new one.
"""
from __future__ import annotations

from typing import Any

import streamlit as st

from components.theme import confidence_badge_html


def verification_badge(verified: bool) -> str:
    """A small markdown badge for a narrative card's citation-verifier result."""
    return "✅ Verified" if verified else "⚠️ Unverified"


def top_strengths(fit_components: dict[str, float], n: int = 3) -> list[tuple[str, float]]:
    """The `n` largest *positive* `fit_components` entries, descending.

    `fit_components[aspect] = weight * (post_mean - DECISION_LAMBDA * ci_width)`
    can be negative (docs/interfaces.md); a negative entry is a weak
    contribution, not a "strength", so it's excluded rather than labeled one.
    """
    positive = [item for item in fit_components.items() if item[1] > 0]
    return sorted(positive, key=lambda kv: kv[1], reverse=True)[:n]


def recommendation_card(
    hotel_name: str,
    rank: int,
    score: float,
    appendix_entry: dict[str, Any],
    narrative: dict[str, Any] | None,
) -> None:
    """One profile's ranked hotel: score, confidence, strengths, conditions,
    narrative, and an expandable evidence appendix. `rank`/`score`/`hotel_name`
    come from `recommendations.json`; everything else from `appendix_entry`
    (that profile's `evidence_appendix.json` block for this hotel).
    """
    confidence = appendix_entry.get("confidence", "low")
    with st.container(border=True):
        st.markdown(f"#### #{rank} · {hotel_name}")
        cols = st.columns(2)
        cols[0].metric("Utility score", f"{score:.3f}")
        cols[1].markdown(f"**Confidence:** {confidence_badge_html(confidence)}", unsafe_allow_html=True)
        strengths = top_strengths(appendix_entry.get("fit_components", {}))
        if strengths:
            st.caption("Strengths: " + ", ".join(f"{aspect} ({value:+.2f})" for aspect, value in strengths))
        conditions = appendix_entry.get("conditions", [])
        for condition in conditions:
            st.info(condition, icon="ℹ️")
        if narrative is not None:
            st.write(narrative.get("text", ""))
        with st.expander("Evidence appendix"):
            st.write("Evidence IDs:", ", ".join(appendix_entry.get("evidence_ids", [])) or "—")
            notes = appendix_entry.get("contradiction_notes", [])
            for note in notes:
                st.warning(f"**{note['aspect']}** ({note['tag']}): {note.get('llm_note') or 'no elaboration available'}")


def narrative_card(card: dict[str, Any], confidence: str | None = None) -> None:
    """One narrative card: text, citations, verification badge, per-claim detail.

    `confidence` is looked up by the caller from `evidence_appendix.json`
    (keyed by profile_id/hotel_id) -- narrative cards themselves carry no
    confidence field, so this stays optional rather than fabricated.
    """
    with st.container(border=True):
        st.markdown(f"#### {card['hotel_name']} · {card['profile_id']}")
        st.write(card.get("text", ""))
        badge_line = f"{verification_badge(card.get('verified', False))} · generator: {card.get('generator', '—')}"
        if confidence is not None:
            badge_line += f" · {confidence_badge_html(confidence)} confidence"
        st.markdown(badge_line, unsafe_allow_html=True)
        with st.expander("Claims and citations"):
            for claim in card.get("claims", []):
                # Matches prism.narrative.build_claim_prompt's own >= 0 boundary.
                polarity = "positive" if claim.get("polarity", 0) >= 0 else "negative"
                st.markdown(f"- **{claim['aspect']}** ({polarity}, {claim.get('generator', '—')}): {claim['text']}")
                st.caption("Cited evidence: " + ", ".join(claim.get("evidence_ids", [])))
