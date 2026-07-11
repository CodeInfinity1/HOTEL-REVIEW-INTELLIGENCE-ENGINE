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
