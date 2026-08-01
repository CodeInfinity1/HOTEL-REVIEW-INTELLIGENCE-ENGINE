"""Unit + integration tests for prism.credibility (M5, Phase P4).

Covers the per-hotel verified/unverified significance test, trust-flag
classification (inflated/deflated/clean), the minimum-sample-size guard,
per-row credibility weighting (base discount, flagged discount, floor),
determinism, parquet serialization, the build orchestrator (evidence
integration), and the stage-05 CLI. Golden-fact and corpus-wide integration
tests skip when the raw data is absent.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prism import config, credibility, data_io, evidence

# --------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------
def _reviews_frame(hotel_ratings: dict[str, tuple[list[int], list[int]]]) -> pd.DataFrame:
    """Build a minimal, correctly-typed reviews frame for credibility tests.

    ``hotel_ratings`` maps hotel_id -> (verified_ratings, unverified_ratings).
    Only the columns credibility.compute_trust_flags actually needs are
    populated; this stays a valid subset of prism.data_io's REVIEW_COLUMNS.
    """
    rows = []
    rid = 0
    for hotel_id, (verified_ratings, unverified_ratings) in hotel_ratings.items():
        for rating in verified_ratings:
            rows.append({"review_id": f"R{rid}", "hotel_id": hotel_id, "rating": rating, "verified": True})
            rid += 1
        for rating in unverified_ratings:
            rows.append({"review_id": f"R{rid}", "hotel_id": hotel_id, "rating": rating, "verified": False})
            rid += 1
    df = pd.DataFrame(rows)
    df["review_id"] = df["review_id"].astype("string")
    df["hotel_id"] = df["hotel_id"].astype("string")
    df["rating"] = df["rating"].astype("Int64")
    df["verified"] = df["verified"].astype("boolean")
    return df


@pytest.fixture
def mixed_reviews() -> pd.DataFrame:
    """Three hotels covering every flag outcome, all above the min-n guard."""
    rng = np.random.default_rng(42)
    n = 40
    return _reviews_frame(
        {
            # Inflated: unverified skew clearly higher.
            "HINF": (list(rng.integers(2, 4, size=n)), list(rng.integers(4, 6, size=n))),
            # Deflated: unverified skew clearly lower.
            "HDEF": (list(rng.integers(4, 6, size=n)), list(rng.integers(1, 3, size=n))),
            # Clean: same distribution both sides.
            "HCLEAN": (list(rng.integers(2, 5, size=n)), list(rng.integers(2, 5, size=n))),
        }
    )


@pytest.fixture
def oracle_backend(oracle) -> evidence.OracleBackend:
    return evidence.OracleBackend(oracle)


def _load_stage05():
    """Import scripts/05_credibility.py (name starts with a digit -> load by path)."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "05_credibility.py"
    spec = importlib.util.spec_from_file_location("stage05", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# compute_trust_flags: significance + flag classification
# --------------------------------------------------------------------------
def test_hotel_with_significant_inflation_is_flagged_inflated():
    reviews = _reviews_frame({"H1": ([2, 2, 3, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 2, 3],
                                       [5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5])})
    flags = credibility.compute_trust_flags(reviews)
    row = flags.set_index("hotel_id").loc["H1"]
    assert row["flag"] == config.FLAG_INFLATED
    assert row["rating_gap_signed"] > 0
    assert row["p_value"] < config.CREDIBILITY_ALPHA


def test_hotel_with_significant_deflation_is_flagged_deflated():
    reviews = _reviews_frame({"H1": ([5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4],
                                       [2, 2, 3, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 2, 3, 2])})
    flags = credibility.compute_trust_flags(reviews)
    row = flags.set_index("hotel_id").loc["H1"]
    assert row["flag"] == config.FLAG_DEFLATED
    assert row["rating_gap_signed"] < 0
    assert row["p_value"] < config.CREDIBILITY_ALPHA


def test_hotel_with_insignificant_gap_is_not_flagged():
    rng = np.random.default_rng(7)
    verified = list(rng.integers(2, 5, size=40))
    unverified = list(rng.integers(2, 5, size=20))
    reviews = _reviews_frame({"H1": (verified, unverified)})
    flags = credibility.compute_trust_flags(reviews)
    row = flags.set_index("hotel_id").loc["H1"]
    assert row["flag"] == config.FLAG_CLEAN


def test_minimum_sample_size_guard_blocks_flagging_despite_large_gap():
    # A tiny (below CREDIBILITY_MIN_GROUP_N) unverified group with a huge gap
    # must never be flagged -- there isn't enough evidence to trust the test.
    n_unverified = config.CREDIBILITY_MIN_GROUP_N - 1
    reviews = _reviews_frame({"H1": ([2] * 40, [5] * n_unverified)})
    flags = credibility.compute_trust_flags(reviews)
    row = flags.set_index("hotel_id").loc["H1"]
    assert row["flag"] == config.FLAG_CLEAN
    assert pd.isna(row["p_value"])


def test_minimum_sample_size_guard_applies_to_verified_side_too():
    n_verified = config.CREDIBILITY_MIN_GROUP_N - 1
    reviews = _reviews_frame({"H1": ([2] * n_verified, [5] * 40)})
    flags = credibility.compute_trust_flags(reviews)
    row = flags.set_index("hotel_id").loc["H1"]
    assert row["flag"] == config.FLAG_CLEAN
    assert pd.isna(row["p_value"])


def test_compute_trust_flags_one_row_per_hotel(mixed_reviews):
    flags = credibility.compute_trust_flags(mixed_reviews)
    assert set(flags["hotel_id"]) == {"HINF", "HDEF", "HCLEAN"}
    assert len(flags) == 3
    assert list(flags.columns) == list(credibility.TRUST_FLAGS_COLUMNS)


def test_compute_trust_flags_counts_match_input(mixed_reviews):
    flags = credibility.compute_trust_flags(mixed_reviews).set_index("hotel_id")
    assert int(flags.loc["HINF", "n_verified"]) == 40
    assert int(flags.loc["HINF", "n_unverified"]) == 40


def test_compute_trust_flags_is_deterministic(mixed_reviews):
    first = credibility.compute_trust_flags(mixed_reviews)
    second = credibility.compute_trust_flags(mixed_reviews)
    pd.testing.assert_frame_equal(first, second)


def test_compute_trust_flags_rejects_null_hotel_id(mixed_reviews):
    # groupby("hotel_id") silently drops null-key rows by default; a null
    # hotel_id must be rejected explicitly rather than have those reviews
    # vanish from the trust-flag output with no error or warning.
    reviews = mixed_reviews.copy()
    reviews.loc[0, "hotel_id"] = pd.NA
    with pytest.raises(ValueError, match="hotel_id"):
        credibility.compute_trust_flags(reviews)


# --------------------------------------------------------------------------
# apply_credibility_weights
# --------------------------------------------------------------------------
def _tiny_evidence(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["hotel_id"] = df["hotel_id"].astype("string")
    df["verified"] = df["verified"].astype("boolean")
    return df


def test_weights_applied_correctly_by_flag_and_verified_status():
    evidence_df = _tiny_evidence(
        [
            {"hotel_id": "HFLAGGED", "verified": True},
            {"hotel_id": "HFLAGGED", "verified": False},
            {"hotel_id": "HCLEAN", "verified": True},
            {"hotel_id": "HCLEAN", "verified": False},
        ]
    )
    trust_flags = pd.DataFrame(
        {
            "hotel_id": pd.array(["HFLAGGED", "HCLEAN"], dtype="string"),
            "n_verified": [40, 40],
            "n_unverified": [40, 40],
            "rating_gap_signed": [0.5, 0.01],
            "p_value": [0.001, 0.9],
            "flag": [config.FLAG_INFLATED, config.FLAG_CLEAN],
        }
    )
    weighted = credibility.apply_credibility_weights(evidence_df, trust_flags)
    by_row = weighted.set_index(["hotel_id", "verified"])["cred_weight"]

    assert by_row.loc[("HFLAGGED", True)] == config.CRED_WEIGHT_VERIFIED
    assert by_row.loc[("HCLEAN", True)] == config.CRED_WEIGHT_VERIFIED
    assert by_row.loc[("HCLEAN", False)] == pytest.approx(config.CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT)
    assert by_row.loc[("HFLAGGED", False)] == pytest.approx(
        config.CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT * config.CRED_WEIGHT_FLAGGED_DISCOUNT
    )


def test_deflated_hotel_also_gets_the_flagged_discount():
    """A deflated hotel's unverified reviews are just as unreliable as an
    inflated hotel's -- both directions of a significant gap get the extra
    discount, not only inflation."""
    evidence_df = _tiny_evidence([{"hotel_id": "HDEF", "verified": False}])
    trust_flags = pd.DataFrame(
        {
            "hotel_id": pd.array(["HDEF"], dtype="string"),
            "n_verified": [40], "n_unverified": [40],
            "rating_gap_signed": [-0.5], "p_value": [0.001],
            "flag": [config.FLAG_DEFLATED],
        }
    )
    weighted = credibility.apply_credibility_weights(evidence_df, trust_flags)
    assert weighted["cred_weight"].iloc[0] == pytest.approx(
        config.CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT * config.CRED_WEIGHT_FLAGGED_DISCOUNT
    )


def test_weight_floor_is_respected(monkeypatch):
    monkeypatch.setattr(config, "CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT", 0.05)
    monkeypatch.setattr(config, "CRED_WEIGHT_FLAGGED_DISCOUNT", 0.05)
    evidence_df = _tiny_evidence([{"hotel_id": "HFLAGGED", "verified": False}])
    trust_flags = pd.DataFrame(
        {
            "hotel_id": pd.array(["HFLAGGED"], dtype="string"),
            "n_verified": [40], "n_unverified": [40],
            "rating_gap_signed": [0.5], "p_value": [0.001],
            "flag": [config.FLAG_INFLATED],
        }
    )
    weighted = credibility.apply_credibility_weights(evidence_df, trust_flags)
    # 0.05 * 0.05 = 0.0025, far below any sane floor -> clipped.
    assert weighted["cred_weight"].iloc[0] == pytest.approx(config.CRED_WEIGHT_FLOOR)


def test_apply_credibility_weights_unknown_hotel_defaults_to_unflagged():
    """A hotel absent from trust_flags (e.g. filtered out upstream) must not
    crash the merge; it is treated as unflagged (base discount only)."""
    evidence_df = _tiny_evidence([{"hotel_id": "HGHOST", "verified": False}])
    trust_flags = pd.DataFrame(
        {
            "hotel_id": pd.array([], dtype="string"),
            "n_verified": pd.array([], dtype="int64"),
            "n_unverified": pd.array([], dtype="int64"),
            "rating_gap_signed": pd.array([], dtype="float64"),
            "p_value": pd.array([], dtype="float64"),
            "flag": pd.array([], dtype="string"),
        }
    )
    weighted = credibility.apply_credibility_weights(evidence_df, trust_flags)
    assert weighted["cred_weight"].iloc[0] == pytest.approx(config.CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def test_validate_trust_flags_flags_invalid_flag_value():
    bad = pd.DataFrame(
        {
            "hotel_id": pd.array(["H1"], dtype="string"),
            "n_verified": [40], "n_unverified": [40],
            "rating_gap_signed": [0.5], "p_value": [0.001],
            "flag": ["not_a_real_flag"],
        }
    )
    report = credibility.validate_trust_flags(bad)
    assert not report.ok
    assert any(i.code == "invalid_flag" for i in report.errors)


def test_validate_trust_flags_ok_on_well_formed_input(mixed_reviews):
    flags = credibility.compute_trust_flags(mixed_reviews)
    report = credibility.validate_trust_flags(flags)
    assert report.ok


def test_validate_trust_flags_flags_null_flag_value():
    bad = pd.DataFrame(
        {
            "hotel_id": pd.array(["H1"], dtype="string"),
            "n_verified": [40], "n_unverified": [40],
            "rating_gap_signed": [0.5], "p_value": [0.001],
            "flag": pd.array([None], dtype="string"),
        }
    )
    report = credibility.validate_trust_flags(bad)
    assert not report.ok
    assert any(i.code == "null_flag" for i in report.errors)
    # A null flag must not also be silently accepted as a valid vocabulary value.
    assert not any(i.code == "invalid_flag" for i in report.errors)


def test_validate_trust_flags_flags_null_sample_count():
    bad = pd.DataFrame(
        {
            "hotel_id": pd.array(["H1"], dtype="string"),
            "n_verified": pd.array([None], dtype="Int64"), "n_unverified": [40],
            "rating_gap_signed": [0.5], "p_value": [0.001],
            "flag": [config.FLAG_CLEAN],
        }
    )
    report = credibility.validate_trust_flags(bad)
    assert not report.ok
    assert any(i.code == "null_sample_count" for i in report.errors)


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------
def test_trust_flags_parquet_round_trip(mixed_reviews, tmp_path):
    flags = credibility.compute_trust_flags(mixed_reviews)
    out = tmp_path / "trust_flags.parquet"
    credibility.write_trust_flags_parquet(flags, out)
    reloaded = credibility.load_trust_flags(out)
    pd.testing.assert_frame_equal(flags, reloaded)


def test_load_trust_flags_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        credibility.load_trust_flags(tmp_path / "nope.parquet")


# --------------------------------------------------------------------------
# Build orchestrator (evidence integration)
# --------------------------------------------------------------------------
def test_build_credibility_adds_cred_weight_to_evidence(sample_raw_reviews, oracle_backend):
    # The bundled 4-review sample corpus is far too small to trigger a flag;
    # this integration test checks the wiring (evidence gains cred_weight,
    # verified rows get full weight), not the statistics.
    reviews_df = data_io.normalize_reviews(sample_raw_reviews)
    evidence_df = evidence.extract_evidence(reviews_df, oracle_backend)

    result = credibility.build_credibility(reviews=reviews_df, evidence=evidence_df, write=False)

    assert "cred_weight" in result.evidence.columns
    assert result.report.ok
    verified_rows = result.evidence[result.evidence["verified"].astype("boolean")]
    assert (verified_rows["cred_weight"] == config.CRED_WEIGHT_VERIFIED).all()
    # No evidence dropped or reordered by the join.
    assert len(result.evidence) == len(evidence_df)
    assert list(result.evidence["evidence_id"]) == list(evidence_df["evidence_id"])


def test_build_credibility_writes_both_artifacts(sample_raw_reviews, oracle_backend, tmp_path):
    reviews_df = data_io.normalize_reviews(sample_raw_reviews)
    evidence_df = evidence.extract_evidence(reviews_df, oracle_backend)
    trust_flags_out = tmp_path / "trust_flags.parquet"
    evidence_out = tmp_path / "evidence.parquet"

    result = credibility.build_credibility(
        reviews=reviews_df, evidence=evidence_df,
        trust_flags_out=trust_flags_out, evidence_out=evidence_out, write=True,
    )

    assert trust_flags_out.exists()
    assert evidence_out.exists()
    assert "cred_weight" in evidence.load_evidence(evidence_out).columns
    assert result.trust_flags_path == trust_flags_out
    assert result.evidence_path == evidence_out


# --------------------------------------------------------------------------
# CLI (stage 05)
# --------------------------------------------------------------------------
def test_cli_success(sample_raw_reviews, oracle, tmp_path):
    reviews_df = data_io.normalize_reviews(sample_raw_reviews)
    evidence_df = evidence.extract_evidence(reviews_df, evidence.OracleBackend(oracle))
    reviews_path = tmp_path / "reviews.parquet"
    evidence_in = tmp_path / "evidence_in.parquet"
    data_io.write_reviews_parquet(reviews_df, reviews_path)
    evidence.write_evidence_parquet(evidence_df, evidence_in)

    trust_flags_out = tmp_path / "trust_flags.parquet"
    evidence_out = tmp_path / "evidence_out.parquet"

    stage05 = _load_stage05()
    rc = stage05.main([
        "--reviews", str(reviews_path),
        "--evidence", str(evidence_in),
        "--trust-flags-out", str(trust_flags_out),
        "--evidence-out", str(evidence_out),
    ])
    assert rc == 0
    assert trust_flags_out.exists()
    assert evidence_out.exists()


def test_cli_missing_reviews_returns_2(tmp_path):
    stage05 = _load_stage05()
    rc = stage05.main(["--reviews", str(tmp_path / "nope.parquet")])
    assert rc == 2


# --------------------------------------------------------------------------
# Golden facts against the real corpus (skip if raw data absent)
# --------------------------------------------------------------------------
GOLDEN_INFLATED = ("H074", "H035", "H118", "H080")
GOLDEN_DEFLATED = ("H084",)


@pytest.fixture(scope="session")
def real_trust_flags(real_reviews_df) -> pd.DataFrame:
    return credibility.compute_trust_flags(real_reviews_df)


def test_golden_inflated_hotels_flagged(real_trust_flags):
    by_hotel = real_trust_flags.set_index("hotel_id")
    for hotel_id in GOLDEN_INFLATED:
        assert by_hotel.loc[hotel_id, "flag"] == config.FLAG_INFLATED, hotel_id


def test_golden_deflated_hotel_flagged_inverse(real_trust_flags):
    by_hotel = real_trust_flags.set_index("hotel_id")
    for hotel_id in GOLDEN_DEFLATED:
        assert by_hotel.loc[hotel_id, "flag"] == config.FLAG_DEFLATED, hotel_id


def test_majority_of_hotels_unflagged(real_trust_flags):
    n_clean = int((real_trust_flags["flag"] == config.FLAG_CLEAN).sum())
    assert n_clean >= 80, f"only {n_clean}/120 hotels clean"


def test_no_hotel_below_min_group_n_is_flagged(real_trust_flags):
    below_min = real_trust_flags[
        (real_trust_flags["n_verified"] < config.CREDIBILITY_MIN_GROUP_N)
        | (real_trust_flags["n_unverified"] < config.CREDIBILITY_MIN_GROUP_N)
    ]
    assert (below_min["flag"] == config.FLAG_CLEAN).all()
