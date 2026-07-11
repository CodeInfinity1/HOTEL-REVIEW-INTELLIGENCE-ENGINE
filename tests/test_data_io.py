"""Unit + integration tests for prism.data_io (M1)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from prism import config, data_io


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------
def test_normalize_types_and_derived_columns(sample_raw_reviews):
    df = data_io.normalize_reviews(sample_raw_reviews)

    assert list(df.columns) == list(data_io.REVIEW_COLUMNS)
    assert len(df) == 4

    # Derived: city parsed from the text after the final comma.
    assert set(df["city"].astype("string")) == {"Lisbon"}

    # Types.
    assert pd.api.types.is_datetime64_any_dtype(df["review_date"])
    assert str(df["rating"].dtype) == "Int64"
    assert str(df["verified"].dtype) == "boolean"
    assert isinstance(df["city"].dtype, pd.CategoricalDtype)

    # year_month formatting.
    row = df.loc[df["review_id"] == "T001"].iloc[0]
    assert row["year_month"] == "2024-06"


def test_normalize_preserves_missing_traveler_type(sample_raw_reviews):
    df = data_io.normalize_reviews(sample_raw_reviews)
    t002 = df.loc[df["review_id"] == "T002"].iloc[0]
    assert pd.isna(t002["traveler_type"])
    # ~25% of the tiny sample is null (1 of 4).
    assert df["traveler_type"].isna().sum() == 1


def test_normalize_empty_raises():
    with pytest.raises(ValueError):
        data_io.normalize_reviews([])


def test_normalize_missing_required_field_raises(sample_raw_reviews):
    broken = [dict(sample_raw_reviews[0])]
    del broken[0]["rating"]
    with pytest.raises(ValueError):
        data_io.normalize_reviews(broken)


def test_city_parsing_handles_multiword_city():
    raw = [
        {
            "review_id": "X1", "hotel_id": "H1",
            "hotel_name": "Hotel del Aurora, San Francisco",
            "hotel_category": "4-star", "rating": 4,
            "review_date": "2024-01-01", "review_text": "Overall a solid choice.",
            "verified": True, "traveler_type": "solo",
        }
    ]
    df = data_io.normalize_reviews(raw)
    assert df.iloc[0]["city"] == "San Francisco"


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def test_validate_clean_sample_has_no_errors(sample_raw_reviews):
    df = data_io.normalize_reviews(sample_raw_reviews)
    report = data_io.validate_reviews(df, n_raw=len(sample_raw_reviews))
    assert report.ok  # warnings (e.g. row-count drift) are allowed; errors are not
    assert report.n_hotels == 1
    assert report.n_rows == 4


def test_validate_detects_duplicate_id(sample_raw_reviews):
    dupes = sample_raw_reviews + [dict(sample_raw_reviews[0])]
    df = data_io.normalize_reviews(dupes)
    report = data_io.validate_reviews(df)
    assert not report.ok
    assert any(i.code == "duplicate_review_id" for i in report.errors)


def test_validate_detects_bad_rating(sample_raw_reviews):
    bad = [dict(sample_raw_reviews[0])]
    bad[0]["rating"] = 9
    df = data_io.normalize_reviews(bad)
    report = data_io.validate_reviews(df)
    assert not report.ok
    assert any(i.code == "rating_out_of_range" for i in report.errors)


def test_validate_detects_unparseable_date(sample_raw_reviews):
    bad = [dict(sample_raw_reviews[0])]
    bad[0]["review_date"] = "not-a-date"
    df = data_io.normalize_reviews(bad)
    report = data_io.validate_reviews(df)
    assert not report.ok
    assert any(i.code == "unparseable_date" for i in report.errors)


# --------------------------------------------------------------------------
# Persistence round-trip
# --------------------------------------------------------------------------
def test_parquet_round_trip(sample_raw_reviews, tmp_path):
    df = data_io.normalize_reviews(sample_raw_reviews)
    out = tmp_path / "reviews.parquet"
    data_io.write_reviews_parquet(df, out)
    assert out.exists()

    reloaded = data_io.load_reviews(out)
    assert list(reloaded.columns) == list(data_io.REVIEW_COLUMNS)
    assert len(reloaded) == len(df)
    assert pd.api.types.is_datetime64_any_dtype(reloaded["review_date"])


def test_load_reviews_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data_io.load_reviews(tmp_path / "nope.parquet")


def test_load_raw_reviews_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data_io.load_raw_reviews(tmp_path / "nope.json")


def test_load_raw_reviews_malformed_json_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ this is not json ]", encoding="utf-8")
    with pytest.raises(ValueError):
        data_io.load_raw_reviews(bad)


def test_profiles_passthrough_round_trip(tmp_path):
    profiles = [{"profile_id": "P01", "description": "Test traveler."}]
    out = tmp_path / "profiles_raw.json"
    data_io.write_profiles_passthrough(profiles, out)
    assert json.loads(out.read_text(encoding="utf-8")) == profiles


# --------------------------------------------------------------------------
# Integration against the real corpus (skips if raw data absent)
# --------------------------------------------------------------------------
def test_real_corpus_shape_and_quality(real_reviews_df):
    df = real_reviews_df
    assert len(df) == config.EXPECTED_N_REVIEWS
    assert df["hotel_id"].nunique() == config.EXPECTED_N_HOTELS

    report = data_io.validate_reviews(df, n_raw=len(df))
    assert report.ok, f"unexpected errors: {report.errors}"
    assert report.date_min == config.EXPECTED_DATE_MIN
    assert report.date_max == config.EXPECTED_DATE_MAX
    assert abs(report.traveler_type_null_rate - config.EXPECTED_TRAVELER_TYPE_NULL_RATE) < 0.05
