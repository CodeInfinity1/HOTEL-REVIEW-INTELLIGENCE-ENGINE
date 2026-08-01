"""Unit + integration tests for prism.decision (M8, Phase P6).

Written test-first per EXECUTION_PLAN.md §10 ("Schema non-compliance: binary
fail with judges. Mitigation: validator test written before M8"): the schema
validator test below (test_validate_recommendation_schema_*) exists before
prism/decision.py does.

Covers: travel-month resolution, per-dim utility contribution (incl. the
neutral fallback for a never-mentioned dim), the hard-constraint abstention
gate, ranking + deterministic tie-break, the schema-exact recommendation
block, the 5-way contradiction taxonomy, the evidence appendix, the build
orchestrator, the stage-08 CLI, and golden persona facts (P24/P35
divergence, P44 abstention) reproduced against the real corpus.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from prism import config, profiles

# --------------------------------------------------------------------------
# Schema validator — test-first, against the toolkit's literal sample output
# (Hackathon Participant Toolkit, "sample schema output for hotel problem
# statement"). Field names, nesting, and types below are copied verbatim.
# --------------------------------------------------------------------------
_TOOLKIT_SAMPLE = {
    "profile_id": "P01",
    "archetype": "solo_female_culture",
    "desired_dims": ["safety", "local_culture", "location_central"],
    "top_hotels": [
        {"rank": 1, "hotel_id": "H044", "hotel_name": "Hotel del Aurora, San Francisco",
         "hotel_category": "4-star", "score": 3.065},
        {"rank": 2, "hotel_id": "H010", "hotel_name": "Hotel del Plaza, Tokyo",
         "hotel_category": "3-star", "score": 3.052},
        {"rank": 3, "hotel_id": "H093", "hotel_name": "Hotel Harbour, Seoul",
         "hotel_category": "5-star", "score": 2.087},
        {"rank": 4, "hotel_id": "H002", "hotel_name": "Hotel Belmont, Singapore",
         "hotel_category": "4-star", "score": 2.079},
        {"rank": 5, "hotel_id": "H011", "hotel_name": "The Orchid, Bangkok",
         "hotel_category": "4-star", "score": 2.075},
    ],
}


def test_validate_recommendation_schema_accepts_toolkit_sample_verbatim():
    from prism import decision
    decision.validate_recommendation_schema(_TOOLKIT_SAMPLE)  # must not raise


@pytest.mark.parametrize("missing_key", ["profile_id", "archetype", "desired_dims", "top_hotels"])
def test_validate_recommendation_schema_rejects_missing_top_level_key(missing_key):
    from prism import decision
    block = {k: v for k, v in _TOOLKIT_SAMPLE.items() if k != missing_key}
    with pytest.raises(decision.SchemaValidationError):
        decision.validate_recommendation_schema(block)


@pytest.mark.parametrize("missing_key", ["rank", "hotel_id", "hotel_name", "hotel_category", "score"])
def test_validate_recommendation_schema_rejects_missing_top_hotels_key(missing_key):
    from prism import decision
    block = json.loads(json.dumps(_TOOLKIT_SAMPLE))
    del block["top_hotels"][0][missing_key]
    with pytest.raises(decision.SchemaValidationError):
        decision.validate_recommendation_schema(block)


def test_validate_recommendation_schema_rejects_extra_top_level_key():
    """The schema block is sacred -- EXECUTION_PLAN.md §7: 'nothing extra
    inside this structure; all richness lives in the appendix'."""
    from prism import decision
    block = {**_TOOLKIT_SAMPLE, "confidence": 0.9}
    with pytest.raises(decision.SchemaValidationError):
        decision.validate_recommendation_schema(block)


def test_validate_recommendation_schema_rejects_wrong_types():
    from prism import decision
    block = json.loads(json.dumps(_TOOLKIT_SAMPLE))
    block["top_hotels"][0]["rank"] = "1"  # str, not int
    with pytest.raises(decision.SchemaValidationError):
        decision.validate_recommendation_schema(block)


def test_validate_recommendation_schema_rejects_non_five_top_hotels():
    from prism import decision
    block = json.loads(json.dumps(_TOOLKIT_SAMPLE))
    block["top_hotels"] = block["top_hotels"][:4]
    with pytest.raises(decision.SchemaValidationError):
        decision.validate_recommendation_schema(block)


# --------------------------------------------------------------------------
# resolve_travel_month
# --------------------------------------------------------------------------
def test_resolve_travel_month_now_resolves_to_grid_end():
    from prism import decision
    assert decision.resolve_travel_month("now") == config.BELIEF_GRID_END


def test_resolve_travel_month_passthrough_for_explicit_month():
    from prism import decision
    assert decision.resolve_travel_month("2025-06") == "2025-06"


def test_resolve_travel_month_rejects_month_past_grid_end():
    """Regression: a month in the belief-engine's forecast horizon (past
    BELIEF_GRID_END) has NaN post_mean/ci_low/ci_high/n_eff in beliefs.parquet
    (only forecast_mean/low/high are populated there) -- scoring against it
    must fail loudly, not silently produce NaN scores and a non-JSON-valid
    'NaN' literal in the schema-exact recommendations.json."""
    from prism import decision
    with pytest.raises(ValueError, match="grid"):
        decision.resolve_travel_month("2026-02")


def test_resolve_travel_month_rejects_month_before_grid_start():
    from prism import decision
    with pytest.raises(ValueError, match="grid"):
        decision.resolve_travel_month("2023-01")


# --------------------------------------------------------------------------
# dim_contribution — pure, small synthetic beliefs frame
# --------------------------------------------------------------------------
def _beliefs_row(hotel_id, aspect, month, post_mean, ci_low, ci_high, n_eff, regime_id=0):
    return {
        "hotel_id": hotel_id, "aspect": aspect, "year_month": month,
        "pos_w": 1.0, "neg_w": 1.0, "post_mean": post_mean, "ci_low": ci_low,
        "ci_high": ci_high, "n_eff": n_eff, "regime_id": regime_id,
        "forecast_mean": float("nan"), "forecast_low": float("nan"), "forecast_high": float("nan"),
    }


def test_dim_contribution_penalizes_wide_interval():
    from prism import decision
    beliefs_df = pd.DataFrame([
        _beliefs_row("H001", "spa", "2025-12", 0.8, 0.75, 0.85, 50.0),
        _beliefs_row("H002", "spa", "2025-12", 0.8, 0.20, 0.99, 3.0),
    ])
    narrow = decision.dim_contribution(beliefs_df, "H001", "spa", weight=1.0, month="2025-12")
    wide = decision.dim_contribution(beliefs_df, "H002", "spa", weight=1.0, month="2025-12")
    assert narrow > wide


def test_dim_contribution_neutral_fallback_when_aspect_never_mentioned():
    from prism import decision
    beliefs_df = pd.DataFrame([_beliefs_row("H001", "spa", "2025-12", 0.8, 0.75, 0.85, 50.0)])
    contribution = decision.dim_contribution(beliefs_df, "H001", "beach", weight=1.0, month="2025-12")
    expected = config.DECISION_NEUTRAL_MEAN - config.DECISION_LAMBDA * config.DECISION_MAX_CI_WIDTH
    assert contribution == pytest.approx(expected)


def test_dim_contribution_scales_with_weight():
    from prism import decision
    beliefs_df = pd.DataFrame([_beliefs_row("H001", "spa", "2025-12", 0.8, 0.75, 0.85, 50.0)])
    full = decision.dim_contribution(beliefs_df, "H001", "spa", weight=1.0, month="2025-12")
    half = decision.dim_contribution(beliefs_df, "H001", "spa", weight=0.5, month="2025-12")
    assert half == pytest.approx(full / 2.0)


# --------------------------------------------------------------------------
# hard_constraint_gate
# --------------------------------------------------------------------------
def test_hard_constraint_gate_passes_with_sufficient_evidence():
    from prism import decision
    beliefs_df = pd.DataFrame([_beliefs_row("H001", "accessibility", "2025-12", 0.9, 0.7, 0.99, 50.0)])
    reason = decision.hard_constraint_gate(beliefs_df, "H001", ("accessibility",), "2025-12")
    assert reason is None


def test_hard_constraint_gate_excludes_on_missing_belief_row():
    from prism import decision
    beliefs_df = pd.DataFrame([_beliefs_row("H001", "spa", "2025-12", 0.9, 0.7, 0.99, 50.0)])
    reason = decision.hard_constraint_gate(beliefs_df, "H001", ("accessibility",), "2025-12")
    assert reason is not None
    assert "accessibility" in reason


def test_hard_constraint_gate_excludes_on_thin_evidence():
    from prism import decision
    beliefs_df = pd.DataFrame([_beliefs_row("H001", "accessibility", "2025-12", 0.9, 0.1, 0.99, 3.0)])
    reason = decision.hard_constraint_gate(beliefs_df, "H001", ("accessibility",), "2025-12")
    assert reason is not None


def test_hard_constraint_gate_passes_with_no_hard_constraints():
    from prism import decision
    beliefs_df = pd.DataFrame([_beliefs_row("H001", "spa", "2025-12", 0.9, 0.7, 0.99, 50.0)])
    assert decision.hard_constraint_gate(beliefs_df, "H001", (), "2025-12") is None


# --------------------------------------------------------------------------
# CLI smoke (mirrors other stageNN test patterns)
# --------------------------------------------------------------------------
def _load_stage_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "08_recommend.py"
    spec = importlib.util.spec_from_file_location("stage08", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage08_cli_runs_end_to_end(tmp_path):
    stage08 = _load_stage_module()
    rec_out = tmp_path / "recommendations.json"
    appendix_out = tmp_path / "evidence_appendix.json"
    exit_code = stage08.main(["--recommendations-out", str(rec_out), "--appendix-out", str(appendix_out)])
    assert exit_code == 0
    assert rec_out.exists()
    assert appendix_out.exists()


# --------------------------------------------------------------------------
# Contradiction taxonomy
# --------------------------------------------------------------------------
def _evidence_rows(rows):
    return pd.DataFrame(rows, columns=["evidence_id", "hotel_id", "aspect", "polarity", "review_date"])


def test_has_mixed_evidence_true_when_both_polarities_present():
    from prism import decision
    ev = _evidence_rows([
        ("R1#0", "H001", "quiet", 1, "2024-01-01"),
        ("R2#0", "H001", "quiet", -1, "2024-06-01"),
    ])
    assert decision.has_mixed_evidence(ev, "H001", "quiet") is True


def test_has_mixed_evidence_false_when_single_polarity():
    from prism import decision
    ev = _evidence_rows([
        ("R1#0", "H001", "quiet", 1, "2024-01-01"),
        ("R2#0", "H001", "quiet", 1, "2024-06-01"),
    ])
    assert decision.has_mixed_evidence(ev, "H001", "quiet") is False


def _empty_events():
    return pd.DataFrame(columns=["hotel_id", "aspect", "event_type", "at_month", "direction", "magnitude", "p_value"])


def _empty_seasonality():
    return pd.DataFrame(columns=["hotel_id", "aspect", "month_of_year", "effect", "p_value", "significant"])


def _empty_trust_flags():
    return pd.DataFrame(columns=["hotel_id", "n_verified", "n_unverified", "rating_gap_signed", "p_value", "flag"])


def test_classify_contradiction_temporal_when_event_present():
    from prism import decision
    events = pd.DataFrame([{
        "hotel_id": "H001", "aspect": "quiet", "event_type": "changepoint", "at_month": "2025-01",
        "direction": "down", "magnitude": -0.3, "p_value": 0.02,
    }])
    tag = decision.classify_contradiction(
        "H001", "quiet", _empty_beliefs("H001", "quiet"), events, _empty_seasonality(), _empty_trust_flags(),
    )
    assert tag == config.CONTRADICTION_TEMPORAL


def test_classify_contradiction_seasonal_when_significant_and_no_event():
    from prism import decision
    seasonality = pd.DataFrame([{
        "hotel_id": "H001", "aspect": "quiet", "month_of_year": 4, "effect": 0.4, "p_value": 0.01, "significant": True,
    }])
    tag = decision.classify_contradiction(
        "H001", "quiet", _empty_beliefs("H001", "quiet"), _empty_events(), seasonality, _empty_trust_flags(),
    )
    assert tag == config.CONTRADICTION_SEASONAL


def _empty_beliefs(hotel_id, aspect):
    return pd.DataFrame([_beliefs_row(hotel_id, aspect, config.BELIEF_GRID_END, 0.5, 0.4, 0.6, 20.0)])


def test_classify_contradiction_persona_valence_when_duality_lopsided():
    from prism import decision
    beliefs = pd.DataFrame([
        _beliefs_row("H001", "quiet", config.BELIEF_GRID_END, 0.5, 0.3, 0.7, 20.0),
        _beliefs_row("H001", "nightlife", config.BELIEF_GRID_END, 0.85, 0.7, 0.95, 20.0),
    ])
    tag = decision.classify_contradiction(
        "H001", "quiet", beliefs, _empty_events(), _empty_seasonality(), _empty_trust_flags(),
    )
    assert tag == config.CONTRADICTION_PERSONA_VALENCE


def test_classify_contradiction_credibility_when_hotel_flagged():
    from prism import decision
    trust_flags = pd.DataFrame([{"hotel_id": "H001", "n_verified": 100, "n_unverified": 20,
                                  "rating_gap_signed": 0.5, "p_value": 0.01, "flag": "inflated"}])
    tag = decision.classify_contradiction(
        "H001", "food", _empty_beliefs("H001", "food"), _empty_events(), _empty_seasonality(), trust_flags,
    )
    assert tag == config.CONTRADICTION_CREDIBILITY


def test_classify_contradiction_residual_when_nothing_else_applies():
    from prism import decision
    tag = decision.classify_contradiction(
        "H001", "food", _empty_beliefs("H001", "food"), _empty_events(), _empty_seasonality(), _empty_trust_flags(),
    )
    assert tag == config.CONTRADICTION_RESIDUAL


def test_classify_contradiction_temporal_beats_seasonal_when_both_present():
    from prism import decision
    events = pd.DataFrame([{
        "hotel_id": "H001", "aspect": "quiet", "event_type": "trend", "at_month": "2025-12",
        "direction": "up", "magnitude": 0.1, "p_value": 0.03,
    }])
    seasonality = pd.DataFrame([{
        "hotel_id": "H001", "aspect": "quiet", "month_of_year": 4, "effect": 0.4, "p_value": 0.01, "significant": True,
    }])
    tag = decision.classify_contradiction(
        "H001", "quiet", _empty_beliefs("H001", "quiet"), events, seasonality, _empty_trust_flags(),
    )
    assert tag == config.CONTRADICTION_TEMPORAL


# --------------------------------------------------------------------------
# Evidence appendix
# --------------------------------------------------------------------------
def _spec(profile_id="PX", weights=None, hard_constraints=(), category_prior=None):
    weights = weights if weights is not None else {"spa": 1.0}
    return profiles.PreferenceSpec(
        profile_id=profile_id, archetype="test_archetype",
        desired_dims=tuple(weights) + tuple(hard_constraints),
        weights=weights, hard_constraints=hard_constraints,
        category_prior=category_prior, source_text="test",
    )


def test_build_evidence_appendix_has_entry_per_ranked_hotel():
    from prism import decision

    spec = _spec(weights={"spa": 1.0})
    beliefs = pd.DataFrame([_beliefs_row("H001", "spa", config.BELIEF_GRID_END, 0.8, 0.7, 0.9, 40.0)])
    ranking = decision.rank_profile(beliefs, pd.DataFrame([
        {"hotel_id": "H001", "hotel_name": "Test Hotel", "hotel_category": "4-star"},
    ]), spec, config.BELIEF_GRID_END)

    appendix = decision.build_evidence_appendix(
        spec, ranking, _evidence_rows([]), beliefs, _empty_events(), _empty_seasonality(), _empty_trust_flags(),
        config.BELIEF_GRID_END,
    )
    assert set(appendix["hotels"]) == {"H001"}
    entry = appendix["hotels"]["H001"]
    assert set(entry) == {"fit_components", "confidence", "conditions", "contradiction_notes", "evidence_ids"}
    assert entry["confidence"] == config.CONFIDENCE_HIGH


def test_build_evidence_appendix_includes_exclusions():
    from prism import decision

    spec = _spec(hard_constraints=("accessibility",), weights={})
    beliefs = pd.DataFrame([_beliefs_row("H001", "spa", config.BELIEF_GRID_END, 0.8, 0.7, 0.9, 40.0)])
    ranking = decision.rank_profile(beliefs, pd.DataFrame([
        {"hotel_id": "H001", "hotel_name": "Test Hotel", "hotel_category": "4-star"},
    ]), spec, config.BELIEF_GRID_END)

    appendix = decision.build_evidence_appendix(
        spec, ranking, _evidence_rows([]), beliefs, _empty_events(), _empty_seasonality(), _empty_trust_flags(),
        config.BELIEF_GRID_END,
    )
    assert appendix["exclusions"] == [{"hotel_id": "H001", "reason": "insufficient evidence on accessibility (no mentions at 2025-12)"}]
    assert appendix["hotels"] == {}


def test_build_evidence_appendix_cites_evidence_ids_for_desired_dims():
    from prism import decision

    spec = _spec(weights={"spa": 1.0})
    beliefs = pd.DataFrame([_beliefs_row("H001", "spa", config.BELIEF_GRID_END, 0.8, 0.7, 0.9, 40.0)])
    ranking = decision.rank_profile(beliefs, pd.DataFrame([
        {"hotel_id": "H001", "hotel_name": "Test Hotel", "hotel_category": "4-star"},
    ]), spec, config.BELIEF_GRID_END)
    evidence = _evidence_rows([
        ("R1#0", "H001", "spa", 1, "2024-01-01"),
        ("R2#0", "H001", "food", 1, "2024-01-01"),  # not a desired dim -> must not be cited
    ])

    appendix = decision.build_evidence_appendix(
        spec, ranking, evidence, beliefs, _empty_events(), _empty_seasonality(), _empty_trust_flags(),
        config.BELIEF_GRID_END,
    )
    assert appendix["hotels"]["H001"]["evidence_ids"] == ["R1#0"]


def test_build_evidence_appendix_attaches_llm_note_when_reasoner_provided():
    from prism import decision

    spec = _spec(weights={"quiet": 1.0})
    beliefs = pd.DataFrame([
        _beliefs_row("H001", "quiet", config.BELIEF_GRID_END, 0.5, 0.3, 0.7, 20.0),
        _beliefs_row("H001", "nightlife", config.BELIEF_GRID_END, 0.85, 0.7, 0.95, 20.0),
    ])
    ranking = decision.rank_profile(beliefs, pd.DataFrame([
        {"hotel_id": "H001", "hotel_name": "Test Hotel", "hotel_category": "4-star"},
    ]), spec, config.BELIEF_GRID_END)
    evidence = _evidence_rows([
        ("R1#0", "H001", "quiet", 1, "2024-01-01"),
        ("R2#0", "H001", "quiet", -1, "2024-06-01"),
    ])

    class _StubReasoner:
        def generate(self, prompt):
            return "Stubbed elaboration."

    appendix = decision.build_evidence_appendix(
        spec, ranking, evidence, beliefs, _empty_events(), _empty_seasonality(), _empty_trust_flags(),
        config.BELIEF_GRID_END, reasoner=_StubReasoner(),
    )
    notes = appendix["hotels"]["H001"]["contradiction_notes"]
    assert len(notes) == 1
    assert notes[0]["aspect"] == "quiet"
    assert notes[0]["tag"] == config.CONTRADICTION_PERSONA_VALENCE
    assert notes[0]["llm_note"] == "Stubbed elaboration."


def test_build_evidence_appendix_llm_note_is_none_without_reasoner():
    from prism import decision

    spec = _spec(weights={"quiet": 1.0})
    beliefs = pd.DataFrame([
        _beliefs_row("H001", "quiet", config.BELIEF_GRID_END, 0.5, 0.3, 0.7, 20.0),
        _beliefs_row("H001", "nightlife", config.BELIEF_GRID_END, 0.85, 0.7, 0.95, 20.0),
    ])
    ranking = decision.rank_profile(beliefs, pd.DataFrame([
        {"hotel_id": "H001", "hotel_name": "Test Hotel", "hotel_category": "4-star"},
    ]), spec, config.BELIEF_GRID_END)
    evidence = _evidence_rows([
        ("R1#0", "H001", "quiet", 1, "2024-01-01"),
        ("R2#0", "H001", "quiet", -1, "2024-06-01"),
    ])

    appendix = decision.build_evidence_appendix(
        spec, ranking, evidence, beliefs, _empty_events(), _empty_seasonality(), _empty_trust_flags(),
        config.BELIEF_GRID_END, reasoner=None,
    )
    notes = appendix["hotels"]["H001"]["contradiction_notes"]
    assert notes[0]["llm_note"] is None


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
def test_build_decisions_produces_valid_schema_for_all_profiles():
    from prism import decision

    result = decision.build_decisions(write=False, reasoner=None)
    assert len(result.recommendations) == config.EXPECTED_N_PROFILES
    for block in result.recommendations:
        decision.validate_recommendation_schema(block)
    assert set(result.evidence_appendix) == {b["profile_id"] for b in result.recommendations}


def test_build_decisions_writes_both_artifacts(tmp_path):
    from prism import decision

    rec_path = tmp_path / "recommendations.json"
    appendix_path = tmp_path / "evidence_appendix.json"
    result = decision.build_decisions(recommendations_out=rec_path, appendix_out=appendix_path, write=True, reasoner=None)
    assert rec_path.exists() and appendix_path.exists()
    assert result.recommendations_path == rec_path
    assert result.appendix_path == appendix_path

    on_disk = json.loads(rec_path.read_text())
    assert len(on_disk) == config.EXPECTED_N_PROFILES


def test_build_decisions_output_is_deterministic(tmp_path):
    from prism import decision

    out1 = tmp_path / "a.json"
    out2 = tmp_path / "b.json"
    decision.build_decisions(recommendations_out=out1, appendix_out=tmp_path / "app_a.json", write=True, reasoner=None)
    decision.build_decisions(recommendations_out=out2, appendix_out=tmp_path / "app_b.json", write=True, reasoner=None)
    assert out1.read_text() == out2.read_text()


# --------------------------------------------------------------------------
# Golden persona facts (reproduced against the real corpus)
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_decision_result():
    from prism import decision
    return decision.build_decisions(write=False, reasoner=None)


def test_golden_p44_wheelchair_triggers_at_least_one_exclusion(real_decision_result):
    appendix = real_decision_result.evidence_appendix["P44"]
    assert len(appendix["exclusions"]) >= 1
    for excl in appendix["exclusions"]:
        assert "insufficient evidence" in excl["reason"]


def test_golden_p24_p35_diverge_on_a_shared_hotel(real_decision_result):
    """EXECUTION_PLAN.md M8 exit criterion: P24 (solo wellness) vs P35
    (nightlife group) must produce a visibly divergent ranking including at
    least one shared hotel ranked oppositely.

    Reproduced against the real corpus: P24 and P35's *top-5* lists are
    fully disjoint (their weighted dims barely overlap -- spa/cleanliness
    vs location/nightlife/value), so "oppositely ranked" is verified across
    each profile's full 120-hotel ranking instead of the top-5 slice alone
    -- a stronger, not weaker, form of the same claim: a hotel near the top
    for one profile and near the bottom for the other.
    """
    from prism import decision, data_io
    from prism import beliefs as beliefs_mod

    by_id = {b["profile_id"]: b for b in real_decision_result.recommendations}
    p24_top5 = {h["hotel_id"] for h in by_id["P24"]["top_hotels"]}
    p35_top5 = {h["hotel_id"] for h in by_id["P35"]["top_hotels"]}
    assert p24_top5 != p35_top5

    reviews_df = data_io.load_reviews()
    beliefs_df = beliefs_mod.load_beliefs()
    catalog = decision._hotel_catalog(reviews_df)
    month = decision.resolve_travel_month("now")
    specs = {s.profile_id: s for s in profiles.parse_profiles(data_io.load_raw_profiles())}

    p24_full = decision.rank_profile(beliefs_df, catalog, specs["P24"], month, top_n=len(catalog))
    p35_full = decision.rank_profile(beliefs_df, catalog, specs["P35"], month, top_n=len(catalog))
    p24_rank = {h.hotel_id: i for i, h in enumerate(p24_full.ranked, start=1)}
    p35_rank = {h.hotel_id: i for i, h in enumerate(p35_full.ranked, start=1)}
    shared = set(p24_rank) & set(p35_rank)

    # A hotel PRISM would rank in one profile's top 10 while ranking it in
    # the other's bottom 10 (of ~120 hotels) is an unambiguous "same hotel,
    # opposite verdict" -- the demo-worthy claim EXECUTION_PLAN names.
    flips = [
        h for h in shared
        if (p24_rank[h] <= 10 and p35_rank[h] >= len(catalog) - 10)
        or (p35_rank[h] <= 10 and p24_rank[h] >= len(catalog) - 10)
    ]
    assert flips, "expected at least one hotel ranked oppositely (top-10 vs bottom-10) between P24 and P35"


def test_stage08_cli_exits_cleanly_on_out_of_range_travel_month(tmp_path):
    stage08 = _load_stage_module()
    exit_code = stage08.main([
        "--travel-month", "2026-06",
        "--recommendations-out", str(tmp_path / "recommendations.json"),
        "--appendix-out", str(tmp_path / "evidence_appendix.json"),
    ])
    assert exit_code == 2
