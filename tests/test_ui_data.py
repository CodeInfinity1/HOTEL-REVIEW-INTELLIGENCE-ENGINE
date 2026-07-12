"""Tests for components.data's loaders against the real committed artifacts.

Every artifact this project ships is present in this checkout (see README's
"Outputs" table), so these are integration tests against the real files, not
fixtures -- consistent with how the rest of the test suite golden-tests
against the full corpus.
"""
from __future__ import annotations

import pandas as pd
import pytest

from components import data
from prism import config


def _clear_caches() -> None:
    data.get_reviews.clear()
    data.get_evidence.clear()
    data.get_beliefs.clear()
    data.get_events.clear()
    data.get_seasonality.clear()
    data.get_trust_flags.clear()
    data.get_profiles_parsed.clear()
    data.get_recommendations.clear()
    data.get_evidence_appendix.clear()
    data.get_narratives.clear()
    data.get_classifier_metrics.clear()
    data.get_hotel_index.clear()
    data.get_profile_index.clear()
    data.get_repo_stats.clear()


@pytest.fixture(autouse=True)
def clear_caches():
    _clear_caches()
    yield
    _clear_caches()


def test_get_reviews_loads_real_artifact():
    df = data.get_reviews()
    assert isinstance(df, pd.DataFrame)
    assert {"hotel_id", "hotel_name", "rating", "review_date"} <= set(df.columns)
    assert len(df) > 0


def test_get_evidence_loads_real_artifact():
    df = data.get_evidence()
    assert isinstance(df, pd.DataFrame)
    assert "cred_weight" in df.columns


def test_get_beliefs_events_seasonality_trust_flags_load():
    assert isinstance(data.get_beliefs(), pd.DataFrame)
    assert isinstance(data.get_events(), pd.DataFrame)
    assert isinstance(data.get_seasonality(), pd.DataFrame)
    assert isinstance(data.get_trust_flags(), pd.DataFrame)


def test_get_profiles_parsed_returns_preference_specs():
    specs = data.get_profiles_parsed()
    assert specs is not None
    assert len(specs) == 50
    assert specs[0].profile_id


def test_get_recommendations_and_appendix_load_json():
    recs = data.get_recommendations()
    appendix = data.get_evidence_appendix()
    assert isinstance(recs, list) and len(recs) == 50
    assert isinstance(appendix, dict) and len(appendix) == 50


def test_get_narratives_loads():
    cards = data.get_narratives()
    assert isinstance(cards, list)
    assert len(cards) == 250


def test_get_classifier_metrics_loads():
    metrics = data.get_classifier_metrics()
    assert isinstance(metrics, dict)
    assert "accuracy" in metrics


def test_missing_artifact_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REVIEWS_PARQUET_PATH", tmp_path / "missing.parquet")
    assert data.get_reviews() is None


def test_hotel_index_maps_hotel_id_to_name():
    index = data.get_hotel_index()
    assert index is not None
    sample_id = next(iter(index))
    assert "hotel_name" in index[sample_id]
    assert "hotel_category" in index[sample_id]


def test_profile_index_maps_profile_id_to_spec():
    index = data.get_profile_index()
    assert index is not None
    sample = next(iter(index.values()))
    assert sample.profile_id in index


def test_artifact_hint_names_the_producing_script():
    assert "03_extract.py" in data.artifact_hint("evidence")
    assert "06_beliefs.py" in data.artifact_hint("beliefs")


def test_repo_stats_reads_version_and_counts_tests():
    stats = data.get_repo_stats()
    assert isinstance(stats["version"], str) and stats["version"]
    assert isinstance(stats["test_count"], int) and stats["test_count"] > 0


def test_missing_artifact_warning_does_not_raise():
    data.missing_artifact_warning("reviews")  # bare-mode Streamlit call; must not raise


def test_malformed_artifact_returns_none_instead_of_raising(monkeypatch, tmp_path):
    bad_json = tmp_path / "evidence_appendix.json"
    bad_json.write_text("{not valid json")
    monkeypatch.setattr(config, "EVIDENCE_APPENDIX_JSON_PATH", bad_json)
    assert data.get_evidence_appendix() is None


def test_latest_realized_month_skips_forecast_rows():
    """A plain `.max()` on year_month would pick a forecast row (NaN
    post_mean) instead of the latest month with a real posterior -- the
    exact bug this regression test catches (found via manual verification
    against the real corpus during Hotel Explorer's review)."""
    beliefs_df = pd.DataFrame(
        {
            "year_month": ["2025-11", "2025-12", "2026-01", "2026-02"],
            "post_mean": [0.6, 0.65, None, None],
        }
    )
    assert data.latest_realized_month(beliefs_df) == "2025-12"


def test_latest_realized_month_none_when_all_forecast():
    beliefs_df = pd.DataFrame({"year_month": ["2026-01"], "post_mean": [None]})
    assert data.latest_realized_month(beliefs_df) is None


def test_appendix_entry_returns_the_nested_hotel_block():
    appendix = {"P01": {"hotels": {"H001": {"confidence": "high"}}, "exclusions": []}}
    assert data.appendix_entry(appendix, "P01", "H001") == {"confidence": "high"}


def test_appendix_entry_missing_profile_or_hotel_returns_empty_dict():
    appendix = {"P01": {"hotels": {}, "exclusions": []}}
    assert data.appendix_entry(appendix, "P01", "H999") == {}
    assert data.appendix_entry(appendix, "P99", "H001") == {}


def test_hotel_index_returns_none_on_schema_drift_instead_of_raising(monkeypatch):
    """A reviews DataFrame missing an expected column (upstream schema drift)
    must degrade to None, not raise -- found during the final review: every
    other loader routes through _safe's try/except, but get_hotel_index's
    column selection didn't."""
    bad_reviews = pd.DataFrame({"hotel_id": ["H001"], "hotel_name": ["x"], "hotel_category": ["3-star"]})
    monkeypatch.setattr(data, "get_reviews", lambda: bad_reviews)
    assert data.get_hotel_index() is None
