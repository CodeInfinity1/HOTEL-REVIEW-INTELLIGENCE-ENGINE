"""The only module in this UI allowed to read a file from disk.

Every loader below is `None`-safe (missing artifact -> None, never an
exception) and cached: `st.cache_data` for values pages read and may filter
(DataFrames/lists/dicts), `st.cache_resource` for derived lookup indexes
that every page shares by reference. Pages import exclusively from here --
never `pd.read_parquet`, `json.load`, or a `prism.*.load_*` function directly.
"""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import pandas as pd
import streamlit as st

from prism import config
from prism.beliefs import load_beliefs, load_events, load_seasonality
from prism.credibility import load_trust_flags
from prism.data_io import load_reviews
from prism.evidence import load_evidence
from prism.logging_utils import get_logger
from prism.narrative import load_narratives
from prism.profiles import PreferenceSpec, load_profiles_parsed

logger = get_logger(__name__)

T = TypeVar("T")

# Maps a loader's short name to the CLI command that produces its artifact,
# for the "run this stage" message a page shows when the file is missing.
_ARTIFACT_HINTS: dict[str, str] = {
    "reviews": "python scripts/01_ingest.py",
    "evidence": "python scripts/03_extract.py --backend oracle",
    "beliefs": "python scripts/06_beliefs.py",
    "events": "python scripts/06_beliefs.py",
    "seasonality": "python scripts/06_beliefs.py",
    "trust_flags": "python scripts/05_credibility.py",
    "profiles_parsed": "python scripts/07_parse_profiles.py",
    "recommendations": "python scripts/08_recommend.py",
    "evidence_appendix": "python scripts/08_recommend.py",
    "narratives": "python scripts/09_narratives.py",
    "classifier_metrics": "python scripts/04_train_eval.py",
}


def artifact_hint(name: str) -> str:
    """The CLI command that produces the named artifact (for missing-file UI)."""
    return _ARTIFACT_HINTS.get(name, "the corresponding pipeline stage script")


def missing_artifact_warning(name: str) -> None:
    """The one, shared way every page reports a missing artifact.

    Centralizing this (instead of each page hand-writing its own st.warning)
    keeps the message consistent across pages and guarantees every loader's
    None case is actually surfaced, not silently degraded to a dash.
    """
    label = name.replace("_", " ")
    st.warning(f"No {label} data found. Run `{artifact_hint(name)}` to generate this artifact.")


def _safe(path: Path, loader: Callable[[], T]) -> T | None:
    """Missing file -> None. A present-but-unreadable file (mid-write from a
    concurrently running pipeline stage, a schema-drifted JSON payload) also
    -> None rather than a page-crashing exception -- this UI's "never crash
    on a bad artifact" contract, not just a missing one.
    """
    if not path.exists():
        return None
    try:
        return loader()
    except Exception:
        logger.exception("Failed to load artifact at %s; treating as unavailable.", path)
        return None


def _safe_json(path: Path) -> Any | None:
    return _safe(path, lambda: json.loads(path.read_text()))


def appendix_entry(appendix: dict[str, Any], profile_id: str, hotel_id: str) -> dict[str, Any]:
    """`evidence_appendix.json[profile_id]["hotels"][hotel_id]`, or `{}` if
    either key is absent -- the one shared way every page walks this nested
    structure instead of each hand-rolling the same `.get().get().get()` chain.
    """
    return appendix.get(profile_id, {}).get("hotels", {}).get(hotel_id, {})


def latest_realized_month(beliefs_df: pd.DataFrame) -> str | None:
    """The most recent `year_month` in `beliefs_df` that has a real posterior.

    beliefs.parquet appends up to 3 forecast rows past the real grid
    (NaN post_mean/ci_low/ci_high, only forecast_mean/low/high populated) --
    a plain `beliefs_df["year_month"].max()` picks one of those forecast
    months instead of the latest month with an actual belief. None if
    `beliefs_df` has no realized (non-forecast) row at all.
    """
    realized = beliefs_df.dropna(subset=["post_mean"])
    if realized.empty:
        return None
    return str(realized["year_month"].max())


@st.cache_data(show_spinner="Loading reviews…")
def get_reviews() -> pd.DataFrame | None:
    return _safe(config.REVIEWS_PARQUET_PATH, load_reviews)


@st.cache_data(show_spinner="Loading evidence…")
def get_evidence() -> pd.DataFrame | None:
    return _safe(config.EVIDENCE_PARQUET_PATH, load_evidence)


@st.cache_data(show_spinner="Loading beliefs…")
def get_beliefs() -> pd.DataFrame | None:
    return _safe(config.BELIEFS_PARQUET_PATH, load_beliefs)


@st.cache_data(show_spinner="Loading events…")
def get_events() -> pd.DataFrame | None:
    return _safe(config.EVENTS_PARQUET_PATH, load_events)


@st.cache_data(show_spinner="Loading seasonality…")
def get_seasonality() -> pd.DataFrame | None:
    return _safe(config.SEASONALITY_PARQUET_PATH, load_seasonality)


@st.cache_data(show_spinner="Loading trust flags…")
def get_trust_flags() -> pd.DataFrame | None:
    return _safe(config.TRUST_FLAGS_PARQUET_PATH, load_trust_flags)


@st.cache_data(show_spinner="Loading profiles…")
def get_profiles_parsed() -> list[PreferenceSpec] | None:
    return _safe(config.PROFILES_PARSED_JSON_PATH, load_profiles_parsed)


@st.cache_data(show_spinner="Loading recommendations…")
def get_recommendations() -> list[dict[str, Any]] | None:
    return _safe_json(config.RECOMMENDATIONS_JSON_PATH)


@st.cache_data(show_spinner="Loading evidence appendix…")
def get_evidence_appendix() -> dict[str, Any] | None:
    return _safe_json(config.EVIDENCE_APPENDIX_JSON_PATH)


@st.cache_data(show_spinner="Loading narratives…")
def get_narratives() -> list[dict[str, Any]] | None:
    return _safe(config.NARRATIVES_JSON_PATH, load_narratives)


@st.cache_data(show_spinner="Loading classifier metrics…")
def get_classifier_metrics() -> dict[str, Any] | None:
    return _safe_json(config.CLASSIFIER_METRICS_PATH)


@st.cache_resource(show_spinner="Indexing hotels…")
def get_hotel_index() -> dict[str, dict[str, Any]] | None:
    """hotel_id -> {hotel_name, hotel_category, city}, built once, shared."""
    reviews = get_reviews()
    if reviews is None:
        return None
    cols = ["hotel_id", "hotel_name", "hotel_category", "city"]
    try:
        deduped = reviews[cols].drop_duplicates("hotel_id").set_index("hotel_id")
    except KeyError:
        logger.exception("reviews.parquet is missing an expected column; treating the hotel index as unavailable.")
        return None
    # hotel_id is documented as `string` dtype (docs/interfaces.md) -- always
    # a str at runtime; pandas-stubs types DataFrame.to_dict's keys as the
    # more general Hashable, hence the cast.
    return cast(dict[str, dict[str, Any]], deduped.to_dict(orient="index"))


@st.cache_resource(show_spinner="Indexing profiles…")
def get_profile_index() -> dict[str, PreferenceSpec] | None:
    """profile_id -> PreferenceSpec, built once, shared."""
    specs = get_profiles_parsed()
    if specs is None:
        return None
    return {spec.profile_id: spec for spec in specs}


@st.cache_data(show_spinner=False)
def get_repo_stats() -> dict[str, Any]:
    """Repo metadata for the Home page: package version + collected test count.

    Counts `def test_*` occurrences textually rather than importing/running
    pytest, so this stays fast and never executes the test suite as a side
    effect of loading a page.
    """
    pyproject = config.PROJECT_ROOT / "pyproject.toml"
    try:
        version = tomllib.loads(pyproject.read_text())["project"]["version"]
    except FileNotFoundError:
        version = "unknown"
    test_count = 0
    tests_dir = config.PROJECT_ROOT / "tests"
    if tests_dir.exists():
        for test_file in tests_dir.glob("test_*.py"):
            test_count += len(re.findall(r"^def test_", test_file.read_text(), re.MULTILINE))
    return {"version": version, "test_count": test_count}
