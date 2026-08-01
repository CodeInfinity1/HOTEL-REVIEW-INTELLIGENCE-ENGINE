"""Unit + integration tests for prism.narrative (M9, Phase P7).

The structural hallucination guarantee this module is built around: the LLM
never chooses which evidence ids to cite or what polarity a claim has --
both are computed from evidence.parquet *before* any reasoner call
(compute_narrative_claims). The reasoner's only job is wording one sentence
per already-decided claim; verify_card is a second, independent check on
top of that structural guarantee, not the only line of defense (mirrors the
corrupted-fixture testing style of tests/test_decision.py's schema
validator and tests/test_reasoning.py's mocked-failure-mode coverage).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from prism import config, narrative


def _evidence_row(evidence_id, hotel_id, aspect, polarity, review_date="2025-06-01"):
    return {
        "evidence_id": evidence_id,
        "hotel_id": hotel_id,
        "aspect": aspect,
        "polarity": polarity,
        "review_date": review_date,
    }


# --------------------------------------------------------------------------
# compute_narrative_claims
# --------------------------------------------------------------------------
def test_compute_narrative_claims_one_claim_per_aspect_with_evidence():
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
        _evidence_row("R3#0", "H001", "cleanliness", -1),
        _evidence_row("R4#0", "H002", "cleanliness", -1),  # different hotel, must not leak in
    ])
    claims = narrative.compute_narrative_claims(evidence_df, "H001", {"cleanliness", "spa"})
    assert len(claims) == 1  # spa has zero evidence for H001 -> no claim at all
    claim = claims[0]
    assert claim.aspect == "cleanliness"
    assert claim.polarity == 1  # 2 positive, 1 negative -> net positive
    assert set(claim.evidence_ids) == {"R1#0", "R2#0", "R3#0"}


def test_compute_narrative_claims_no_evidence_at_all_yields_no_claim():
    evidence_df = pd.DataFrame([_evidence_row("R1#0", "H001", "cleanliness", 1)])
    claims = narrative.compute_narrative_claims(evidence_df, "H001", {"spa"})
    assert claims == []


def test_compute_narrative_claims_ties_resolve_positive():
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "wifi_work", 1),
        _evidence_row("R2#0", "H001", "wifi_work", -1),
    ])
    claims = narrative.compute_narrative_claims(evidence_df, "H001", {"wifi_work"})
    assert claims[0].polarity == 1


def test_compute_narrative_claims_caps_citations_most_recent_first():
    rows = [
        _evidence_row(f"R{i}#0", "H001", "food", 1, review_date=f"2024-{i:02d}-01")
        for i in range(1, 8)  # 7 rows, dates 2024-01 .. 2024-07
    ]
    evidence_df = pd.DataFrame(rows)
    claims = narrative.compute_narrative_claims(evidence_df, "H001", {"food"})
    claim = claims[0]
    assert len(claim.evidence_ids) == config.NARRATIVE_MAX_CITATIONS_PER_CLAIM
    # most recent (2024-07, 2024-06, ...) kept, oldest dropped
    assert "R7#0" in claim.evidence_ids
    assert "R1#0" not in claim.evidence_ids


def test_compute_narrative_claims_selection_is_order_independent():
    rows = [
        _evidence_row(f"R{i}#0", "H001", "food", 1, review_date=f"2024-{i:02d}-01")
        for i in range(1, 8)
    ]
    forward = narrative.compute_narrative_claims(pd.DataFrame(rows), "H001", {"food"})
    shuffled = narrative.compute_narrative_claims(pd.DataFrame(list(reversed(rows))), "H001", {"food"})
    assert forward[0].evidence_ids == shuffled[0].evidence_ids


def test_compute_narrative_claims_deterministic_tie_break_same_date():
    rows = [_evidence_row(f"R{i}#0", "H001", "food", 1, review_date="2024-01-01") for i in (3, 1, 2)]
    claims = narrative.compute_narrative_claims(pd.DataFrame(rows), "H001", {"food"})
    assert claims[0].evidence_ids == ["R1#0", "R2#0", "R3#0"]


def test_compute_narrative_claims_sorted_by_aspect():
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "wifi_work", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
    ])
    claims = narrative.compute_narrative_claims(evidence_df, "H001", {"wifi_work", "cleanliness"})
    assert [c.aspect for c in claims] == ["cleanliness", "wifi_work"]


# --------------------------------------------------------------------------
# render_fallback_text / build_claim_prompt
# --------------------------------------------------------------------------
def _claim(aspect="cleanliness", polarity=1, evidence_ids=("R1#0", "R2#0"), review_dates=("2025-06-01", "2025-05-01")):
    return narrative.Claim(aspect=aspect, polarity=polarity, evidence_ids=list(evidence_ids), review_dates=list(review_dates))


def test_render_fallback_text_positive_vs_negative():
    positive = narrative.render_fallback_text("Test Grand", _claim(polarity=1))
    negative = narrative.render_fallback_text("Test Grand", _claim(polarity=-1))
    assert "prais" in positive.lower()
    assert "concern" in negative.lower()
    assert "Test Grand" in positive and "Test Grand" in negative


def test_render_fallback_text_uses_dim_display_label():
    text = narrative.render_fallback_text("Test Grand", _claim(aspect="culture"))
    assert "local_culture" in text


def test_build_claim_prompt_never_leaks_sentence_text():
    prompt = narrative.build_claim_prompt("Test Grand", _claim())
    assert "sentence_text" not in prompt
    assert "R1#0" in prompt and "R2#0" in prompt


def test_build_claim_prompt_deterministic_regardless_of_id_order():
    a = narrative.build_claim_prompt("Test Grand", _claim(evidence_ids=("R1#0", "R2#0"), review_dates=("2025-06-01", "2025-05-01")))
    b = narrative.build_claim_prompt("Test Grand", _claim(evidence_ids=("R2#0", "R1#0"), review_dates=("2025-05-01", "2025-06-01")))
    assert a == b


# --------------------------------------------------------------------------
# generate_claim_text (mocked reasoner, mirrors tests/test_reasoning.py)
# --------------------------------------------------------------------------
class _StubReasoner:
    def __init__(self, responses):
        self._responses = list(responses)

    def generate(self, prompt: str) -> str:
        return self._responses.pop(0)


class _RaisingReasoner:
    def generate(self, prompt: str) -> str:
        raise RuntimeError("boom")


def test_generate_claim_text_no_reasoner_falls_back():
    text, generator = narrative.generate_claim_text(None, "Test Grand", _claim())
    assert generator == config.NARRATIVE_GENERATOR_FALLBACK
    assert text == narrative.render_fallback_text("Test Grand", _claim())


def test_generate_claim_text_clean_llm_response_accepted():
    reasoner = _StubReasoner(["Guests loved the room (R1#0, R2#0)."])
    text, generator = narrative.generate_claim_text(reasoner, "Test Grand", _claim())
    assert generator == config.NARRATIVE_GENERATOR_LLM
    assert text == "Guests loved the room (R1#0, R2#0)."


def test_generate_claim_text_raising_reasoner_falls_back_never_raises():
    text, generator = narrative.generate_claim_text(_RaisingReasoner(), "Test Grand", _claim())
    assert generator == config.NARRATIVE_GENERATOR_FALLBACK
    assert text == narrative.render_fallback_text("Test Grand", _claim())


def test_generate_claim_text_foreign_citation_rejected_then_falls_back():
    # R9#9 is not in claim.evidence_ids -> hallucinated citation, both attempts fail
    reasoner = _StubReasoner(["Great stay, see R9#9.", "Also great, per R9#9."])
    text, generator = narrative.generate_claim_text(reasoner, "Test Grand", _claim())
    assert generator == config.NARRATIVE_GENERATOR_FALLBACK


def test_generate_claim_text_flipped_polarity_text_rejected_then_falls_back():
    # claim.polarity=+1 but response is confidently negative -> both attempts fail
    reasoner = _StubReasoner(["Guests found it dirty and rude (R1#0, R2#0).", "Poor, disappointing stay (R1#0, R2#0)."])
    text, generator = narrative.generate_claim_text(reasoner, "Test Grand", _claim(polarity=1))
    assert generator == config.NARRATIVE_GENERATOR_FALLBACK


def test_generate_claim_text_empty_response_treated_as_failed_attempt():
    reasoner = _StubReasoner(["   ", ""])
    text, generator = narrative.generate_claim_text(reasoner, "Test Grand", _claim())
    assert generator == config.NARRATIVE_GENERATOR_FALLBACK


def test_generate_claim_text_second_attempt_can_succeed():
    reasoner = _StubReasoner(["Bad citation R9#9.", "Guests loved it (R1#0, R2#0)."])
    text, generator = narrative.generate_claim_text(reasoner, "Test Grand", _claim())
    assert generator == config.NARRATIVE_GENERATOR_LLM
    assert text == "Guests loved it (R1#0, R2#0)."


# --------------------------------------------------------------------------
# build_card / verify_card -- corrupted-fixture matrix
# --------------------------------------------------------------------------
def _valid_card():
    evidence_ids = ["R1#0", "R2#0"]
    claim = {
        "aspect": "cleanliness", "polarity": 1, "evidence_ids": evidence_ids,
        "text": "Guests praised the clean rooms.", "generator": config.NARRATIVE_GENERATOR_FALLBACK,
    }
    return {
        "profile_id": "P01",
        "hotel_id": "H001",
        "hotel_name": "Test Grand",
        "claims": [claim],
        "text": claim["text"],
        "cited_evidence_ids": evidence_ids,
        "generator": config.NARRATIVE_GENERATOR_FALLBACK,
    }


def _verifier_evidence_df():
    return pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
        _evidence_row("R3#0", "H002", "cleanliness", 1),      # belongs to a different hotel
        _evidence_row("R4#0", "H001", "wifi_work", 1),         # right hotel, wrong aspect
        _evidence_row("R5#0", "H001", "cleanliness", -1),
    ])


def test_verify_card_accepts_clean_card():
    result = narrative.verify_card(_valid_card(), _verifier_evidence_df())
    assert result.ok is True
    assert result.reasons == []


def test_verify_card_rejects_nonexistent_evidence_id():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = ["R1#0", "R999#0"]
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_EVIDENCE_NOT_FOUND in result.reasons


def test_verify_card_rejects_evidence_from_another_hotel():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = ["R1#0", "R3#0"]
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_WRONG_HOTEL in result.reasons


def test_verify_card_rejects_aspect_mismatch_unsupported_claim():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = ["R1#0", "R4#0"]  # R4#0 is wifi_work, claim is cleanliness
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_WRONG_ASPECT in result.reasons


def test_verify_card_rejects_duplicate_evidence_id():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = ["R1#0", "R1#0"]
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_DUPLICATE in result.reasons


def test_verify_card_rejects_empty_evidence_ids():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = []
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_MALFORMED in result.reasons


def test_verify_card_rejects_flipped_polarity_vs_evidence():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = ["R5#0"]  # actual polarity -1
    card["claims"][0]["polarity"] = 1              # claims +1
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_POLARITY_MISMATCH in result.reasons


def test_verify_card_rejects_text_polarity_contradicting_declared_polarity():
    card = _valid_card()
    card["claims"][0]["generator"] = config.NARRATIVE_GENERATOR_LLM
    card["claims"][0]["text"] = "Guests found it dirty, rude, and disappointing."
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_TEXT_POLARITY_MISMATCH in result.reasons


def test_verify_card_ignores_text_polarity_for_fallback_claims_even_if_aspect_name_collides_with_lexicon():
    """Regression: 'cleanliness' contains the positive keyword 'clean', and
    'luxury' contains the stem 'luxur' -- a fallback (never-LLM) claim about
    either aspect must never be rejected on text-polarity grounds purely
    from that vocabulary collision (reproduced against the real corpus)."""
    card = _valid_card()
    card["claims"][0]["aspect"] = "cleanliness"
    card["claims"][0]["polarity"] = -1
    card["claims"][0]["evidence_ids"] = ["R5#0"]  # actual polarity -1, matches
    card["claims"][0]["generator"] = config.NARRATIVE_GENERATOR_FALLBACK
    card["claims"][0]["text"] = narrative.render_fallback_text("Test Grand", narrative.Claim("cleanliness", -1, ["R5#0"], ["2025-01-01"]))
    evidence_df = pd.DataFrame([_evidence_row("R5#0", "H001", "cleanliness", -1)])
    result = narrative.verify_card(card, evidence_df)
    assert result.ok is True
    assert result.reasons == []


def test_verify_card_collects_every_violation_not_just_the_first():
    card = _valid_card()
    card["claims"][0]["evidence_ids"] = ["R1#0", "R1#0", "R999#0"]
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert config.NARRATIVE_REASON_DUPLICATE in result.reasons
    assert config.NARRATIVE_REASON_EVIDENCE_NOT_FOUND in result.reasons


# --------------------------------------------------------------------------
# build_card
# --------------------------------------------------------------------------
def test_build_card_generator_llm_only_if_every_claim_used_llm():
    claim = _claim()
    card = narrative.build_card("P01", "H001", "Test Grand", [(claim, "text one", config.NARRATIVE_GENERATOR_LLM)])
    assert card["generator"] == config.NARRATIVE_GENERATOR_LLM

    card_mixed = narrative.build_card(
        "P01", "H001", "Test Grand",
        [(claim, "text one", config.NARRATIVE_GENERATOR_LLM), (claim, "text two", config.NARRATIVE_GENERATOR_FALLBACK)],
    )
    assert card_mixed["generator"] == config.NARRATIVE_GENERATOR_FALLBACK


def test_build_card_cited_evidence_ids_is_sorted_union():
    claim_a = narrative.Claim("cleanliness", 1, ["R2#0", "R1#0"], ["2025-01-01", "2025-01-01"])
    claim_b = narrative.Claim("wifi_work", 1, ["R3#0"], ["2025-01-01"])
    card = narrative.build_card(
        "P01", "H001", "Test Grand",
        [(claim_a, "text a", config.NARRATIVE_GENERATOR_FALLBACK), (claim_b, "text b", config.NARRATIVE_GENERATOR_FALLBACK)],
    )
    assert card["cited_evidence_ids"] == ["R1#0", "R2#0", "R3#0"]
    assert card["text"] == "text a text b"


# --------------------------------------------------------------------------
# validate_narratives + persistence
# --------------------------------------------------------------------------
def test_validate_narratives_flags_unverified_card():
    card = _valid_card()
    card["verified"] = False
    report = narrative.validate_narratives([card])
    assert not report.ok


def test_validate_narratives_accepts_verified_cards():
    card = _valid_card()
    card["verified"] = True
    report = narrative.validate_narratives([card])
    assert report.ok


def test_write_and_load_narratives_round_trip(tmp_path):
    card = _valid_card()
    card["verified"] = True
    out_path = tmp_path / "narratives.json"
    written = narrative.write_narratives([card], out_path)
    assert written == out_path
    loaded = narrative.load_narratives(out_path)
    assert loaded == [card]


def test_write_narratives_is_deterministic_key_order(tmp_path):
    card_b = {**_valid_card(), "profile_id": "P02", "hotel_id": "H002", "verified": True}
    card_a = {**_valid_card(), "profile_id": "P01", "hotel_id": "H001", "verified": True}
    out_path = tmp_path / "narratives.json"
    narrative.write_narratives([card_b, card_a], out_path)
    loaded = narrative.load_narratives(out_path)
    assert [c["profile_id"] for c in loaded] == ["P01", "P02"]


# --------------------------------------------------------------------------
# compute_narratives / build_narratives orchestration
# --------------------------------------------------------------------------
def _minimal_spec():
    from prism.profiles import PreferenceSpec
    return PreferenceSpec(
        profile_id="P01", archetype="test_archetype", desired_dims=("cleanliness",),
        weights={"cleanliness": 1.0}, hard_constraints=(), category_prior=None, source_text="test",
    )


def _minimal_recommendation():
    return {
        "profile_id": "P01", "archetype": "test_archetype", "desired_dims": ["cleanliness"],
        "top_hotels": [{"rank": 1, "hotel_id": "H001", "hotel_name": "Test Grand", "hotel_category": "4-star", "score": 1.0}],
    }


def _minimal_appendix():
    return {"P01": {"hotels": {"H001": {"fit_components": {}, "confidence": "high", "conditions": [],
                                          "contradiction_notes": [], "evidence_ids": ["R1#0", "R2#0"]}},
                     "exclusions": []}}


def test_compute_narratives_every_card_verified_offline(tmp_path):
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
    ])
    cards = narrative.compute_narratives(
        recommendations=[_minimal_recommendation()], evidence_appendix=_minimal_appendix(),
        specs=[_minimal_spec()], evidence_df=evidence_df, reasoner=None,
    )
    assert len(cards) == 1
    assert cards[0]["verified"] is True
    assert cards[0]["profile_id"] == "P01" and cards[0]["hotel_id"] == "H001"


def test_build_narratives_orchestrator_writes_artifact(tmp_path):
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
    ])
    out = tmp_path / "narratives.json"
    result = narrative.build_narratives(
        recommendations=[_minimal_recommendation()], evidence_appendix=_minimal_appendix(),
        specs=[_minimal_spec()], evidence=evidence_df, reasoner=None, out=out,
    )
    assert result.report.ok
    assert result.narratives_path == out
    assert out.exists()


def test_build_narratives_strict_raises_on_any_unverified_card(monkeypatch, tmp_path):
    evidence_df = pd.DataFrame([_evidence_row("R1#0", "H001", "cleanliness", 1)])

    def _broken_compute(*args, **kwargs):
        return [{**_valid_card(), "verified": False}]

    monkeypatch.setattr(narrative, "compute_narratives", _broken_compute)
    with pytest.raises(narrative.NarrativeIntegrityError):
        narrative.build_narratives(
            recommendations=[_minimal_recommendation()], evidence_appendix=_minimal_appendix(),
            specs=[_minimal_spec()], evidence=evidence_df, reasoner=None, out=tmp_path / "narratives.json",
        )


# --------------------------------------------------------------------------
# CLI (stage 09)
# --------------------------------------------------------------------------
def _load_stage09():
    path = Path(__file__).resolve().parent.parent / "scripts" / "09_narratives.py"
    spec = importlib.util.spec_from_file_location("stage09", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cli_success(tmp_path):
    reco_path = tmp_path / "recommendations.json"
    appendix_path = tmp_path / "evidence_appendix.json"
    evidence_path = tmp_path / "evidence.parquet"
    reco_path.write_text(json.dumps([_minimal_recommendation()]))
    appendix_path.write_text(json.dumps(_minimal_appendix()))
    pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
    ]).to_parquet(evidence_path)

    from prism import profiles as profiles_mod
    profiles_path = tmp_path / "profiles_parsed.json"
    profiles_mod.write_profiles_parsed([_minimal_spec()], profiles_path)

    out_path = tmp_path / "narratives.json"
    stage09 = _load_stage09()
    rc = stage09.main([
        "--recommendations", str(reco_path), "--appendix", str(appendix_path),
        "--evidence", str(evidence_path), "--profiles", str(profiles_path),
        "--out", str(out_path),
    ])
    assert rc == 0
    assert out_path.exists()


def test_cli_missing_recommendations_returns_2(tmp_path):
    stage09 = _load_stage09()
    rc = stage09.main(["--recommendations", str(tmp_path / "nope.json")])
    assert rc == 2


# --------------------------------------------------------------------------
# Golden facts against the real corpus (skip if artifacts absent)
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def real_narrative_build():
    if not config.RECOMMENDATIONS_JSON_PATH.exists() or not config.EVIDENCE_APPENDIX_JSON_PATH.exists():
        pytest.skip("outputs/recommendations.json or evidence_appendix.json not present")
    if not config.EVIDENCE_PARQUET_PATH.exists() or not config.PROFILES_PARSED_JSON_PATH.exists():
        pytest.skip("evidence.parquet or profiles_parsed.json not present")
    return narrative.build_narratives(reasoner=None, write=False, strict=False)


def test_real_corpus_every_card_verified(real_narrative_build):
    n_unverified = sum(1 for card in real_narrative_build.cards if not card["verified"])
    assert n_unverified == 0, f"{n_unverified}/{len(real_narrative_build.cards)} cards failed verification"


def test_real_corpus_exactly_250_cards(real_narrative_build):
    assert len(real_narrative_build.cards) == 250  # 50 profiles x 5 ranked hotels


def test_real_corpus_every_card_cites_at_least_one_evidence_id(real_narrative_build):
    for card in real_narrative_build.cards:
        if card["claims"]:
            assert len(card["cited_evidence_ids"]) >= 1, (card["profile_id"], card["hotel_id"])


# --------------------------------------------------------------------------
# Regression tests -- bugs found and fixed via code review + the real-corpus
# golden test, not assumed correct from the original unit fixtures alone.
# --------------------------------------------------------------------------
def test_generate_claim_text_rejects_negated_positive_keywords_as_negative():
    """'unclean'/'unhelpful' both contain the positive keywords 'clean'/
    'helpful'; a naive substring scan reads them as ambiguous (0) instead of
    negative, letting a wrongly-labeled-positive claim's LLM text slip
    through. Both attempts must be rejected for a claim declared polarity=1."""
    reasoner = _StubReasoner([
        "The room was unclean and the staff were unhelpful (R1#0, R2#0).",
        "Still unclean and unhelpful on the second night (R1#0, R2#0).",
    ])
    text, generator = narrative.generate_claim_text(reasoner, "Test Grand", _claim(polarity=1))
    assert generator == config.NARRATIVE_GENERATOR_FALLBACK


def test_verify_card_accepts_correctly_negative_negated_keyword_text():
    """The flip side: an LLM claim correctly declared polarity=-1, whose text
    uses 'unclean'/'unhelpful', must be accepted, not spuriously flagged."""
    card = _valid_card()
    card["claims"][0]["polarity"] = -1
    card["claims"][0]["evidence_ids"] = ["R5#0"]  # actual polarity -1, matches
    card["claims"][0]["generator"] = config.NARRATIVE_GENERATOR_LLM
    card["claims"][0]["text"] = "The room was unclean and the staff were unhelpful."
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is True


def test_verify_card_rejects_claim_missing_polarity_key_entirely():
    """Regression: `claim.get('polarity', 0)` let a claim with no `polarity`
    key at all silently pass (`sum * 0` is never negative). A missing
    required key must be rejected as malformed, not defaulted away."""
    card = _valid_card()
    del card["claims"][0]["polarity"]
    card["claims"][0]["evidence_ids"] = ["R5#0"]  # actual polarity -1
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_MALFORMED in result.reasons


def test_verify_card_rejects_claim_missing_aspect_key_entirely():
    card = _valid_card()
    del card["claims"][0]["aspect"]
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_MALFORMED in result.reasons


def test_verify_card_missing_hotel_id_never_crashes_and_is_rejected():
    """Regression: `card["hotel_id"]` raised KeyError on a card missing that
    key; a verifier whose purpose is handling corrupted input must degrade
    to a rejection, never a crash."""
    card = _valid_card()
    del card["hotel_id"]
    result = narrative.verify_card(card, _verifier_evidence_df())
    assert result.ok is False
    assert config.NARRATIVE_REASON_WRONG_HOTEL in result.reasons


def test_compute_narrative_claims_evidence_index_matches_boolean_mask_path():
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
    ])
    without_index = narrative.compute_narrative_claims(evidence_df, "H001", {"cleanliness"})
    from prism.decision import _index_evidence
    index = _index_evidence(evidence_df)
    with_index = narrative.compute_narrative_claims(evidence_df, "H001", {"cleanliness"}, evidence_index=index)
    assert without_index == with_index


def test_compute_narrative_claims_restricts_to_allowed_evidence_ids():
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),
        _evidence_row("R3#0", "H001", "cleanliness", 1),
    ])
    claims = narrative.compute_narrative_claims(
        evidence_df, "H001", {"cleanliness"}, allowed_evidence_ids={"R1#0"},
    )
    assert claims[0].evidence_ids == ["R1#0"]


def test_compute_narrative_claims_allowed_evidence_ids_excluding_everything_yields_no_claim():
    evidence_df = pd.DataFrame([_evidence_row("R1#0", "H001", "cleanliness", 1)])
    claims = narrative.compute_narrative_claims(
        evidence_df, "H001", {"cleanliness"}, allowed_evidence_ids={"R999#0"},
    )
    assert claims == []


def test_verify_card_evidence_by_id_matches_default_path():
    card = _valid_card()
    evidence_df = _verifier_evidence_df()
    without_index = narrative.verify_card(card, evidence_df)
    with_index = narrative.verify_card(card, evidence_df, evidence_by_id=evidence_df.set_index("evidence_id"))
    assert without_index == with_index


def test_validate_narratives_flags_empty_card_as_warning_not_error():
    card = {**_valid_card(), "claims": [], "verified": True}
    report = narrative.validate_narratives([card])
    assert report.ok  # a warning, not an error -- it must not block a build
    assert len(report.warnings) == 1
    assert report.warnings[0].code == "empty_card"


def test_validate_narratives_rejects_invalid_generator_value():
    """VALID_NARRATIVE_GENERATORS mirrors prism.beliefs's own VALID_EVENT_TYPES/
    VALID_DIRECTIONS convention: an artifact-level enum is actually checked
    against its domain, not merely declared and left unread."""
    card = {**_valid_card(), "generator": "gpt-5", "verified": True}
    report = narrative.validate_narratives([card])
    assert not report.ok
    assert any(i.code == "invalid_generator" for i in report.errors)


def test_validate_narratives_flags_profile_with_zero_cards_as_warning():
    card = _valid_card()
    card["verified"] = True
    recommendations = [
        {"profile_id": "P01", "top_hotels": []},
        {"profile_id": "P02", "top_hotels": []},  # no cards at all for P02
    ]
    report = narrative.validate_narratives([card], recommendations)
    assert report.ok
    codes = [i.code for i in report.warnings]
    assert "profile_missing_cards" in codes


def test_compute_narratives_restricts_citations_to_appendix_evidence_ids():
    """The card's citations must come only from the profile's own
    evidence_appendix entry for that hotel, not just any evidence.parquet
    row matching hotel+aspect -- ties narrative citations back to what
    Phase P6 already vetted as relevant."""
    evidence_df = pd.DataFrame([
        _evidence_row("R1#0", "H001", "cleanliness", 1),
        _evidence_row("R2#0", "H001", "cleanliness", 1),  # not in the appendix's vetted set
    ])
    appendix = {"P01": {"hotels": {"H001": {"evidence_ids": ["R1#0"]}}, "exclusions": []}}
    cards = narrative.compute_narratives(
        recommendations=[_minimal_recommendation()], evidence_appendix=appendix,
        specs=[_minimal_spec()], evidence_df=evidence_df, reasoner=None,
    )
    assert cards[0]["claims"][0]["evidence_ids"] == ["R1#0"]


def test_compute_narratives_falls_back_to_unrestricted_when_appendix_entry_missing():
    evidence_df = pd.DataFrame([_evidence_row("R1#0", "H001", "cleanliness", 1)])
    cards = narrative.compute_narratives(
        recommendations=[_minimal_recommendation()], evidence_appendix={},
        specs=[_minimal_spec()], evidence_df=evidence_df, reasoner=None,
    )
    assert cards[0]["verified"] is True
    assert cards[0]["cited_evidence_ids"] == ["R1#0"]
