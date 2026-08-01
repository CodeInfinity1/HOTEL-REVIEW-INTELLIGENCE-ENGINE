"""Unit tests for prism.config — the shared vocabularies and invariants."""
from __future__ import annotations

from pathlib import Path

from prism import config


def test_fifteen_unique_aspects():
    assert config.N_ASPECTS == 15
    assert len(config.ASPECTS) == 15
    assert len(set(config.ASPECTS)) == 15
    assert config.ASPECT_SET == frozenset(config.ASPECTS)


def test_roles_and_polarities():
    assert set(config.ROLES) == {
        config.ROLE_OPENER,
        config.ROLE_CLOSER,
        config.ROLE_ASPECT,
        config.ROLE_UNKNOWN,
    }
    assert set(config.VALID_POLARITIES) == {-1, 0, 1}


def test_expected_invariants():
    assert config.EXPECTED_ORACLE_ROWS == 87
    assert config.EXPECTED_N_REVIEWS == 50_000
    assert config.EXPECTED_N_HOTELS == 120
    assert config.EXPECTED_N_PROFILES == 50


def test_paths_are_paths():
    for path in (
        config.PROJECT_ROOT,
        config.RAW_DIR,
        config.PROCESSED_DIR,
        config.ORACLE_MAP_PATH,
        config.REVIEWS_PARQUET_PATH,
        config.EVAL_REPORTS_DIR,
    ):
        assert isinstance(path, Path)
    assert config.ORACLE_MAP_PATH.name == "oracle_map.csv"
    assert config.REVIEWS_PARQUET_PATH.suffix == ".parquet"


def test_ensure_directories_idempotent():
    config.ensure_directories()
    config.ensure_directories()  # second call must not raise
    assert config.PROCESSED_DIR.exists()
    assert config.EVAL_REPORTS_DIR.exists()


def test_belief_engine_paths_are_under_processed_dir():
    for path in (
        config.BELIEFS_PARQUET_PATH,
        config.EVENTS_PARQUET_PATH,
        config.SEASONALITY_PARQUET_PATH,
    ):
        assert isinstance(path, Path)
        assert path.parent == config.PROCESSED_DIR
        assert path.suffix == ".parquet"


def test_belief_engine_grid_spans_the_corpus_date_range():
    assert config.BELIEF_GRID_START == "2024-01"
    assert config.BELIEF_GRID_END == "2025-12"


def test_belief_engine_thresholds_are_sane():
    assert 0.0 < config.BELIEF_CHANGEPOINT_ALPHA < 1.0
    assert 0.0 < config.BELIEF_TREND_ALPHA < 1.0
    assert 0.0 < config.BELIEF_SEASONALITY_ALPHA < 1.0
    assert config.BELIEF_HALF_LIFE_MONTHS > 0
    assert config.BELIEF_PRIOR_ALPHA > 0
    assert config.BELIEF_PRIOR_BETA > 0
    assert 0.0 < config.BELIEF_CI_LEVEL < 1.0
    assert config.BELIEF_MIN_MONTHS_FOR_SCAN > 0
    assert config.BELIEF_SEASONALITY_MIN_SPREAD > 0
    assert config.BELIEF_SEASONALITY_MIN_MONTH_BUCKET_N > 0
    assert config.BELIEF_FORECAST_HORIZON_MONTHS > 0
    assert config.BELIEF_MIN_MONTHS_FOR_FORECAST > 0
    assert config.BELIEF_FORECAST_WIDENING_RATE > 0


def test_event_type_and_direction_vocabularies():
    assert set(config.VALID_EVENT_TYPES) == {
        config.EVENT_TYPE_CHANGEPOINT,
        config.EVENT_TYPE_TREND,
    }
    assert set(config.VALID_DIRECTIONS) == {config.DIRECTION_UP, config.DIRECTION_DOWN}


def test_aspect_overall_is_not_one_of_the_fifteen_aspects():
    assert config.ASPECT_OVERALL not in config.ASPECT_SET


def test_narrative_path_is_under_cache_dir():
    assert isinstance(config.NARRATIVES_JSON_PATH, Path)
    assert config.NARRATIVES_JSON_PATH.parent == config.CACHE_DIR
    assert config.NARRATIVES_JSON_PATH.suffix == ".json"


def test_narrative_thresholds_are_sane():
    assert config.NARRATIVE_MAX_CITATIONS_PER_CLAIM > 0
    assert config.NARRATIVE_MAX_REGENERATE_ATTEMPTS > 0


def test_narrative_generator_vocabulary():
    assert set(config.VALID_NARRATIVE_GENERATORS) == {
        config.NARRATIVE_GENERATOR_LLM,
        config.NARRATIVE_GENERATOR_FALLBACK,
    }


def test_narrative_reason_codes_are_unique():
    reasons = {
        config.NARRATIVE_REASON_EVIDENCE_NOT_FOUND,
        config.NARRATIVE_REASON_WRONG_HOTEL,
        config.NARRATIVE_REASON_WRONG_ASPECT,
        config.NARRATIVE_REASON_DUPLICATE,
        config.NARRATIVE_REASON_MALFORMED,
        config.NARRATIVE_REASON_POLARITY_MISMATCH,
        config.NARRATIVE_REASON_TEXT_POLARITY_MISMATCH,
    }
    assert len(reasons) == 7


def test_narrative_keyword_lexicon_nonempty_and_disjoint():
    positive = set(config.NARRATIVE_POSITIVE_KEYWORDS)
    negative = set(config.NARRATIVE_NEGATIVE_KEYWORDS)
    assert positive and negative
    assert positive.isdisjoint(negative)
