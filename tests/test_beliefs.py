"""Unit + integration tests for prism.beliefs (M6, Phase P5).

Covers the statistical primitives (Pettitt's changepoint test,
deseasonalization + OLS trend test, decayed Beta posterior with regime
reset, Kruskal-Wallis seasonality with the effect-size gate), the
compute_beliefs orchestration, validation, serialization, the build
orchestrator, the stage-06 CLI, and golden-fact/integration checks against
the real corpus (skip when raw data is absent).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prism import beliefs, config, data_io, evidence as evidence_mod

# --------------------------------------------------------------------------
# Pettitt's changepoint test
# --------------------------------------------------------------------------
def test_pettitt_detects_a_clean_step_function():
    # Manually verified during design: a perfect 12/12 step at t=12 gives
    # K=144 (=12*12, the theoretical max for a balanced split) and a tiny
    # asymptotic p-value. This is a permanent regression check for that
    # manual verification.
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(5, 1, 12), rng.normal(2, 1, 12)])
    t_star, k, p = beliefs._pettitt_test(x)
    assert t_star == 12
    assert k == pytest.approx(144.0)
    assert p < 0.001


def test_pettitt_does_not_fire_on_flat_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(3, 1, 40)
    _, _, p = beliefs._pettitt_test(x)
    assert p > config.BELIEF_CHANGEPOINT_ALPHA


def test_pettitt_direction_matches_the_actual_shift():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(2, 0.5, 20), rng.normal(5, 0.5, 20)])
    t_star, k, p = beliefs._pettitt_test(x)
    before, after = x[:t_star].mean(), x[t_star:].mean()
    assert after > before
    assert p < 0.01


# --------------------------------------------------------------------------
# Deseasonalization + OLS trend test
# --------------------------------------------------------------------------
def test_deseasonalize_removes_a_planted_month_effect():
    rng = np.random.default_rng(3)
    month_of_year = np.tile(np.arange(1, 13), 8)  # 96 points, 8 full cycles
    planted_effect = {m: (2.0 if m in (1, 2) else -1.0 if m in (7, 8) else 0.0) for m in range(1, 13)}
    values = np.array([planted_effect[m] for m in month_of_year]) + rng.normal(0, 0.1, len(month_of_year))
    residuals = beliefs._deseasonalize(values, month_of_year)
    # After removing the planted effect, no month's residual mean should be
    # anywhere near the planted magnitude (2.0 / -1.0).
    resid_by_month = pd.Series(residuals).groupby(month_of_year).mean()
    assert resid_by_month.abs().max() < 0.2


def test_deseasonalize_is_robust_to_a_single_nan_value():
    # grand_mean and the month-effect transform must use the same NaN
    # convention; if grand_mean is not NaN-aware, one missing value poisons
    # every residual in the returned array, not just the missing one's.
    rng = np.random.default_rng(8)
    month_of_year = np.tile(np.arange(1, 13), 4)
    values = rng.normal(3, 0.2, len(month_of_year))
    values[5] = np.nan
    residuals = beliefs._deseasonalize(values, month_of_year)
    assert not np.isnan(residuals[0])
    assert not np.isnan(residuals[-1])


def test_trend_test_detects_a_monotonic_ramp():
    rng = np.random.default_rng(4)
    t = np.arange(60, dtype=float)
    values = 0.05 * t + rng.normal(0, 0.3, len(t))
    slope, p = beliefs._trend_test(t, values)
    assert slope > 0
    assert p < config.BELIEF_TREND_ALPHA


def test_trend_test_does_not_fire_on_flat_noise():
    rng = np.random.default_rng(5)
    t = np.arange(60, dtype=float)
    values = rng.normal(3, 1, len(t))
    _, p = beliefs._trend_test(t, values)
    assert p > config.BELIEF_TREND_ALPHA


# --------------------------------------------------------------------------
# Decayed Beta posterior with regime reset
# --------------------------------------------------------------------------
def test_decayed_beta_series_moves_toward_new_evidence():
    n = 12
    pos_w = np.full(n, 5.0)
    neg_w = np.zeros(n)
    regime_ids = np.zeros(n, dtype=int)
    out = beliefs._decayed_beta_series(pos_w, neg_w, regime_ids)
    # Monotonically increasing posterior mean as positive evidence accumulates.
    assert (np.diff(out["post_mean"].to_numpy()) >= -1e-12).all()
    assert out["post_mean"].iloc[-1] > 0.9


def test_decayed_beta_series_reverts_toward_prior_without_evidence():
    n = 24
    pos_w = np.concatenate([np.full(12, 10.0), np.zeros(12)])
    neg_w = np.zeros(n)
    regime_ids = np.zeros(n, dtype=int)
    out = beliefs._decayed_beta_series(pos_w, neg_w, regime_ids)
    # Once evidence stops, decay pulls the posterior mean back down (toward
    # the uninformative Beta(1,1) prior mean of 0.5) as old evidence fades.
    assert out["post_mean"].iloc[-1] < out["post_mean"].iloc[11]


def test_decayed_beta_series_resets_at_regime_boundary():
    n = 12
    pos_w = np.full(n, 10.0)
    neg_w = np.zeros(n)
    regime_ids = np.array([0] * 6 + [1] * 6)
    out = beliefs._decayed_beta_series(pos_w, neg_w, regime_ids)
    # The first month of regime 1 must not carry forward regime 0's
    # accumulated evidence -- n_eff drops back down at the reset.
    assert out["n_eff"].iloc[6] < out["n_eff"].iloc[5]
    assert out["n_eff"].iloc[6] == pytest.approx(pos_w[6])


def test_decayed_beta_series_ci_narrows_with_more_evidence():
    n = 12
    regime_ids = np.zeros(n, dtype=int)
    sparse = beliefs._decayed_beta_series(np.full(n, 1.0), np.zeros(n), regime_ids)
    dense = beliefs._decayed_beta_series(np.full(n, 50.0), np.zeros(n), regime_ids)
    sparse_width = (sparse["ci_high"] - sparse["ci_low"]).iloc[-1]
    dense_width = (dense["ci_high"] - dense["ci_low"]).iloc[-1]
    assert dense_width < sparse_width


# --------------------------------------------------------------------------
# Seasonality test with effect-size gate
# --------------------------------------------------------------------------
def test_seasonality_test_fires_on_a_planted_seasonal_series():
    rng = np.random.default_rng(6)
    month_of_year = np.tile(np.arange(1, 13), 10)
    planted = {m: (1.5 if m == 4 else -0.3 if m == 1 else 0.0) for m in range(1, 13)}
    residuals = np.array([planted[m] for m in month_of_year]) + rng.normal(0, 0.3, len(month_of_year))
    p, spread, effect = beliefs._seasonality_test(residuals, month_of_year)
    assert p < config.BELIEF_SEASONALITY_ALPHA
    assert spread > 1.0
    assert effect[4] > effect[1]


def test_seasonality_test_degenerate_constant_signal_is_untestable_not_present():
    # A constant signal (e.g. an aspect always mentioned with the same fixed
    # polarity) has zero variance -- Kruskal-Wallis's tie-correction would
    # divide by zero. This must be "untestable" (empty effect, matching the
    # <2-testable-groups contract), not a present-but-NaN-p_value row: a
    # present row would leak into seasonality.parquet and contradict the
    # documented "absent = untested, not tested-clean" invariant.
    month_of_year = np.tile(np.arange(1, 13), 5)
    residuals = np.zeros(len(month_of_year))
    p, spread, effect = beliefs._seasonality_test(residuals, month_of_year)
    assert np.isnan(p)
    assert effect == {}


def test_seasonality_test_returns_untestable_below_min_group_n():
    residuals = np.array([1.0, 2.0, 3.0])
    month_of_year = np.array([1, 2, 3])  # each month has only 1 observation
    p, spread, effect = beliefs._seasonality_test(residuals, month_of_year)
    assert np.isnan(p)
    assert effect == {}


def test_seasonality_gate_rejects_statistically_significant_but_trivial_wobble():
    # Reproduces the exact failure mode found empirically during design: a
    # large-n series with a real but sub-star monthly wobble is highly
    # "significant" by p-value alone (p<0.001) yet must not be flagged,
    # because the effect size never reaches a single star of spread.
    rng = np.random.default_rng(7)
    month_of_year = np.tile(np.arange(1, 13), 90)  # n=1080, like H015
    planted = {m: (0.05 if m in (1, 2, 3) else -0.05 if m in (7, 8, 9) else 0.0) for m in range(1, 13)}
    residuals = np.array([planted[m] for m in month_of_year]) + rng.normal(0, 0.5, len(month_of_year))
    p, spread, _ = beliefs._seasonality_test(residuals, month_of_year)
    assert p < 0.05  # the trivial wobble is indeed "significant" by p-value alone
    assert spread < config.BELIEF_SEASONALITY_MIN_SPREAD
    assert not beliefs._is_significant_seasonality(p, spread, config.ASPECT_OVERALL)


def test_seasonality_gate_accepts_a_real_large_spread():
    p, spread = 0.01, 1.5
    assert beliefs._is_significant_seasonality(p, spread, config.ASPECT_OVERALL)


def test_seasonality_gate_for_aspect_rows_ignores_the_rating_scale_spread_floor():
    # Per-aspect seasonality uses polarity (+-1), a different scale than the
    # rating-scale spread floor; gated by p-value and bucket size only.
    p, spread = 0.01, 0.3
    assert beliefs._is_significant_seasonality(p, spread, "cleanliness")


# --------------------------------------------------------------------------
# compute_beliefs orchestration
# --------------------------------------------------------------------------
@pytest.fixture
def oracle_backend(oracle) -> evidence_mod.OracleBackend:
    return evidence_mod.OracleBackend(oracle)


@pytest.fixture
def small_reviews_and_evidence(sample_raw_reviews, oracle_backend):
    reviews_df = data_io.normalize_reviews(sample_raw_reviews)
    evidence_df = evidence_mod.extract_evidence(reviews_df, oracle_backend)
    evidence_df = evidence_df.assign(cred_weight=1.0)
    return reviews_df, evidence_df


def test_compute_beliefs_returns_the_three_expected_frames(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    assert list(result.beliefs.columns) == list(beliefs.BELIEFS_COLUMNS)
    assert list(result.events.columns) == list(beliefs.EVENTS_COLUMNS)
    assert list(result.seasonality.columns) == list(beliefs.SEASONALITY_COLUMNS)


def test_compute_beliefs_includes_the_overall_pseudo_aspect(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    assert config.ASPECT_OVERALL in set(result.beliefs["aspect"])


def test_compute_beliefs_one_row_per_month_per_series_on_the_grid(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    n_months = len(pd.period_range(config.BELIEF_GRID_START, config.BELIEF_GRID_END, freq="M"))
    counts = result.beliefs.groupby(["hotel_id", "aspect"]).size()
    # Every series has at least one row per grid month (forecast rows may add more).
    assert (counts >= n_months).all()


def test_compute_beliefs_includes_a_hotel_with_ratings_but_no_evidence(oracle_backend):
    # A hotel whose reviews all failed to match any scorable aspect sentence
    # (e.g. entirely out-of-template text) has zero evidence rows, but it
    # still has star ratings and must still get an "overall" belief series
    # -- overall only needs `reviews`, not `evidence`.
    reviews = pd.DataFrame(
        {
            "review_id": [f"R{i}" for i in range(10)],
            "hotel_id": "HNOEV",
            "rating": [4] * 10,
            "review_date": pd.date_range("2024-01-01", periods=10, freq="30D"),
        }
    )
    empty_evidence = pd.DataFrame(columns=list(beliefs._REQUIRED_EVIDENCE_COLUMNS) + ["cred_weight"])
    result = beliefs.compute_beliefs(empty_evidence, reviews)
    assert "HNOEV" in set(result.beliefs["hotel_id"])
    hnoev_rows = result.beliefs[result.beliefs["hotel_id"] == "HNOEV"]
    assert set(hnoev_rows["aspect"]) == {config.ASPECT_OVERALL}


def test_compute_beliefs_raises_on_missing_evidence_columns():
    bad = pd.DataFrame({"hotel_id": ["H1"]})
    with pytest.raises(ValueError, match="missing"):
        beliefs.compute_beliefs(bad, pd.DataFrame({"hotel_id": ["H1"], "rating": [5]}))


def test_compute_beliefs_is_deterministic(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    first = beliefs.compute_beliefs(evidence_df, reviews_df)
    second = beliefs.compute_beliefs(evidence_df, reviews_df)
    pd.testing.assert_frame_equal(first.beliefs, second.beliefs)
    pd.testing.assert_frame_equal(first.events, second.events)
    pd.testing.assert_frame_equal(first.seasonality, second.seasonality)


# --------------------------------------------------------------------------
# belief_at reader
# --------------------------------------------------------------------------
def test_belief_at_returns_the_matching_row(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    point = beliefs.belief_at(result.beliefs, "H999", config.ASPECT_OVERALL, "2024-06")
    assert point is not None
    assert point.hotel_id == "H999"
    assert point.aspect == config.ASPECT_OVERALL
    assert 0.0 <= point.post_mean <= 1.0


def test_belief_at_returns_none_for_unknown_combination(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    assert beliefs.belief_at(result.beliefs, "HGHOST", config.ASPECT_OVERALL, "2024-06") is None


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def test_validate_beliefs_ok_on_well_formed_output(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    report = beliefs.validate_beliefs(result.beliefs, result.events, result.seasonality)
    assert report.ok


def test_validate_beliefs_flags_duplicate_belief_key():
    dup = pd.DataFrame(
        [
            {"hotel_id": "H1", "aspect": "overall", "year_month": "2024-01", "pos_w": 1.0,
             "neg_w": 0.0, "post_mean": 0.5, "ci_low": 0.1, "ci_high": 0.9, "n_eff": 1.0,
             "regime_id": 0, "forecast_mean": None, "forecast_low": None, "forecast_high": None},
            {"hotel_id": "H1", "aspect": "overall", "year_month": "2024-01", "pos_w": 2.0,
             "neg_w": 0.0, "post_mean": 0.6, "ci_low": 0.1, "ci_high": 0.9, "n_eff": 2.0,
             "regime_id": 0, "forecast_mean": None, "forecast_low": None, "forecast_high": None},
        ],
        columns=beliefs.BELIEFS_COLUMNS,
    )
    empty_events = pd.DataFrame(columns=beliefs.EVENTS_COLUMNS)
    empty_season = pd.DataFrame(columns=beliefs.SEASONALITY_COLUMNS)
    report = beliefs.validate_beliefs(dup, empty_events, empty_season)
    assert not report.ok
    assert any(i.code == "duplicate_belief_key" for i in report.errors)


def test_validate_beliefs_flags_invalid_event_type():
    empty_beliefs = pd.DataFrame(columns=beliefs.BELIEFS_COLUMNS)
    bad_events = pd.DataFrame(
        [{"hotel_id": "H1", "aspect": "overall", "event_type": "not_a_type",
          "at_month": "2024-01", "direction": config.DIRECTION_UP, "magnitude": 0.1, "p_value": 0.01}],
        columns=beliefs.EVENTS_COLUMNS,
    )
    empty_season = pd.DataFrame(columns=beliefs.SEASONALITY_COLUMNS)
    report = beliefs.validate_beliefs(empty_beliefs, bad_events, empty_season)
    assert not report.ok
    assert any(i.code == "invalid_event_type" for i in report.errors)


def test_validate_beliefs_warns_when_majority_of_hotels_have_an_overall_event():
    # Mirrors credibility.validate_trust_flags's unusually_low_clean_share
    # warning: a soft distributional check on the exact "majority clean"
    # property the golden facts require, not just a test-suite assumption.
    empty_beliefs = pd.DataFrame(columns=beliefs.BELIEFS_COLUMNS)
    events = pd.DataFrame(
        [
            {"hotel_id": f"H{i}", "aspect": config.ASPECT_OVERALL, "event_type": config.EVENT_TYPE_TREND,
             "at_month": "2025-12", "direction": config.DIRECTION_UP, "magnitude": 0.1, "p_value": 0.01}
            for i in range(70)
        ],
        columns=beliefs.EVENTS_COLUMNS,
    )
    empty_season = pd.DataFrame(columns=beliefs.SEASONALITY_COLUMNS)
    report = beliefs.validate_beliefs(empty_beliefs, events, empty_season)
    assert report.ok  # a warning, not an error
    assert any(i.code == "unusually_high_overall_event_rate" for i in report.warnings)


def test_validate_beliefs_flags_out_of_range_month_of_year():
    empty_beliefs = pd.DataFrame(columns=beliefs.BELIEFS_COLUMNS)
    empty_events = pd.DataFrame(columns=beliefs.EVENTS_COLUMNS)
    bad_season = pd.DataFrame(
        [{"hotel_id": "H1", "aspect": "overall", "month_of_year": 13,
          "effect": 0.1, "p_value": 0.01, "significant": True}],
        columns=beliefs.SEASONALITY_COLUMNS,
    )
    report = beliefs.validate_beliefs(empty_beliefs, empty_events, bad_season)
    assert not report.ok
    assert any(i.code == "invalid_month_of_year" for i in report.errors)


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------
def test_beliefs_parquet_round_trip(small_reviews_and_evidence, tmp_path):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    out = tmp_path / "beliefs.parquet"
    beliefs.write_beliefs_parquet(result.beliefs, out)
    reloaded = beliefs.load_beliefs(out)
    pd.testing.assert_frame_equal(result.beliefs, reloaded)


def test_events_parquet_round_trip(small_reviews_and_evidence, tmp_path):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    out = tmp_path / "events.parquet"
    beliefs.write_events_parquet(result.events, out)
    reloaded = beliefs.load_events(out)
    pd.testing.assert_frame_equal(result.events, reloaded)


def test_seasonality_parquet_round_trip(small_reviews_and_evidence, tmp_path):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.compute_beliefs(evidence_df, reviews_df)
    out = tmp_path / "seasonality.parquet"
    beliefs.write_seasonality_parquet(result.seasonality, out)
    reloaded = beliefs.load_seasonality(out)
    pd.testing.assert_frame_equal(result.seasonality, reloaded)


def test_load_beliefs_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        beliefs.load_beliefs(tmp_path / "nope.parquet")


# --------------------------------------------------------------------------
# Build orchestrator
# --------------------------------------------------------------------------
def test_build_beliefs_end_to_end_on_the_sample_corpus(small_reviews_and_evidence):
    reviews_df, evidence_df = small_reviews_and_evidence
    result = beliefs.build_beliefs(reviews=reviews_df, evidence=evidence_df, write=False)
    assert result.report.ok
    assert config.ASPECT_OVERALL in set(result.beliefs["aspect"])


def test_build_beliefs_writes_all_three_artifacts(small_reviews_and_evidence, tmp_path):
    reviews_df, evidence_df = small_reviews_and_evidence
    beliefs_out = tmp_path / "beliefs.parquet"
    events_out = tmp_path / "events.parquet"
    seasonality_out = tmp_path / "seasonality.parquet"
    result = beliefs.build_beliefs(
        reviews=reviews_df, evidence=evidence_df,
        beliefs_out=beliefs_out, events_out=events_out, seasonality_out=seasonality_out,
        write=True,
    )
    assert beliefs_out.exists() and events_out.exists() and seasonality_out.exists()
    assert result.beliefs_path == beliefs_out
    assert result.events_path == events_out
    assert result.seasonality_path == seasonality_out


def test_build_beliefs_missing_evidence_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        beliefs.build_beliefs(evidence_path=tmp_path / "nope.parquet")


# --------------------------------------------------------------------------
# CLI (stage 06)
# --------------------------------------------------------------------------
def _load_stage06():
    import importlib.util
    from pathlib import Path as _Path

    path = _Path(__file__).resolve().parent.parent / "scripts" / "06_beliefs.py"
    spec = importlib.util.spec_from_file_location("stage06", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cli_success(small_reviews_and_evidence, tmp_path):
    reviews_df, evidence_df = small_reviews_and_evidence
    reviews_path = tmp_path / "reviews.parquet"
    evidence_path = tmp_path / "evidence.parquet"
    data_io.write_reviews_parquet(reviews_df, reviews_path)
    evidence_mod.write_evidence_parquet(evidence_df, evidence_path)

    beliefs_out = tmp_path / "beliefs.parquet"
    events_out = tmp_path / "events.parquet"
    seasonality_out = tmp_path / "seasonality.parquet"

    stage06 = _load_stage06()
    rc = stage06.main([
        "--reviews", str(reviews_path), "--evidence", str(evidence_path),
        "--beliefs-out", str(beliefs_out), "--events-out", str(events_out),
        "--seasonality-out", str(seasonality_out),
    ])
    assert rc == 0
    assert beliefs_out.exists() and events_out.exists() and seasonality_out.exists()


def test_cli_missing_evidence_returns_2(tmp_path):
    stage06 = _load_stage06()
    rc = stage06.main(["--evidence", str(tmp_path / "nope.parquet")])
    assert rc == 2


# --------------------------------------------------------------------------
# Golden facts + integration checks against the real corpus.
#
# Skip if raw data is absent (matching the `real_reviews_df` fixture
# convention). H036 (improvement) and H035 (seasonality) are asserted at
# full statistical significance -- both were independently reproduced
# during design across 6+ methods, corpus-wide. H005 and H084's claimed
# "decline" does NOT reach significance under any method tried (best case
# p~=0.12-0.34, corpus rank ~22-84/120 -- see docs/interfaces.md for the
# full derivation); per a user-confirmed design decision, they are asserted
# directionally only, computed independently from the raw rating signal
# (not from beliefs.parquet's evidence-based post_mean, which for H005
# specifically does not reliably move in the same direction -- a disclosed,
# genuine divergence between the rating aggregate and the evidence-based
# belief, documented in docs/interfaces.md rather than papered over).
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def real_evidence():
    if not config.EVIDENCE_PARQUET_PATH.exists():
        pytest.skip(f"Evidence not present at {config.EVIDENCE_PARQUET_PATH}")
    return evidence_mod.load_evidence()


@pytest.fixture(scope="session")
def real_beliefs_result(real_reviews_df, real_evidence):
    return beliefs.compute_beliefs(real_evidence, real_reviews_df)


def test_golden_h036_trend_detected(real_beliefs_result):
    events = real_beliefs_result.events
    row = events[(events["hotel_id"] == "H036") & (events["aspect"] == config.ASPECT_OVERALL)]
    assert len(row) == 1, "expected exactly one overall-level event for H036"
    assert row["event_type"].iloc[0] == config.EVENT_TYPE_TREND
    assert row["direction"].iloc[0] == config.DIRECTION_UP
    assert row["p_value"].iloc[0] < config.BELIEF_TREND_ALPHA


def test_golden_h035_seasonality_detected(real_beliefs_result):
    season = real_beliefs_result.seasonality
    rows = season[(season["hotel_id"] == "H035") & (season["aspect"] == config.ASPECT_OVERALL)]
    assert not rows.empty
    assert rows["significant"].all()
    by_month = rows.set_index("month_of_year")["effect"]
    assert by_month.idxmax() == 4  # April, the reproduced best month
    assert by_month.idxmin() == 1  # January, the reproduced worst month
    spread = by_month.max() - by_month.min()
    assert 1.5 < spread < 2.0  # reproduced empirically at 1.758-1.822


def test_golden_h005_and_h084_directional_decline_only(real_reviews_df):
    # Independently computed from the raw rating signal -- not a
    # significance test, and not read from beliefs.parquet (see the
    # docstring above for why).
    for hotel_id in ("H005", "H084"):
        sub = real_reviews_df[real_reviews_df["hotel_id"] == hotel_id]
        first_quarter = sub[sub["review_date"].dt.to_period("Q").astype(str) == "2024Q1"]
        last_quarter = sub[sub["review_date"].dt.to_period("Q").astype(str) == "2025Q4"]
        assert last_quarter["rating"].mean() < first_quarter["rating"].mean(), hotel_id


def test_majority_of_hotels_have_no_significant_overall_event(real_beliefs_result):
    events = real_beliefs_result.events
    overall_events = events[events["aspect"] == config.ASPECT_OVERALL]
    n_flagged = overall_events["hotel_id"].nunique()
    assert n_flagged < 60, f"{n_flagged}/120 hotels have an overall-level event -- not a minority"


def test_majority_of_hotels_have_no_significant_overall_seasonality(real_beliefs_result):
    season = real_beliefs_result.seasonality
    sig_overall = season[(season["aspect"] == config.ASPECT_OVERALL) & season["significant"]]
    n_flagged = sig_overall["hotel_id"].nunique()
    assert n_flagged < 60, f"{n_flagged}/120 hotels have significant overall seasonality -- not a minority"


def test_interval_narrows_with_review_volume(real_beliefs_result):
    # H099 (100 reviews, the corpus minimum) vs H015 (1084 reviews, the
    # corpus maximum) -- reproduced exactly during design.
    beliefs_df = real_beliefs_result.beliefs
    sparse = beliefs_df[(beliefs_df["hotel_id"] == "H099") & (beliefs_df["aspect"] == config.ASPECT_OVERALL)]
    dense = beliefs_df[(beliefs_df["hotel_id"] == "H015") & (beliefs_df["aspect"] == config.ASPECT_OVERALL)]
    sparse_width = (sparse["ci_high"] - sparse["ci_low"]).dropna().mean()
    dense_width = (dense["ci_high"] - dense["ci_low"]).dropna().mean()
    assert dense_width < sparse_width


def test_build_beliefs_on_the_full_real_corpus(real_reviews_df, real_evidence):
    result = beliefs.build_beliefs(reviews=real_reviews_df, evidence=real_evidence, write=False)
    assert result.report.ok
