"""M1 — Data foundation: load, normalize, validate, and persist the corpus.

This module is the *only* place raw JSON is read and the *only* place the
normalized review table is written or read. Every downstream layer consumes
:func:`load_reviews` and never re-parses the raw files.

Public surface (stable contract for later phases):
    load_raw_reviews(path)          -> list[dict]
    load_raw_profiles(path)         -> list[dict]
    normalize_reviews(raw)          -> pandas.DataFrame
    validate_reviews(df, n_raw)     -> ValidationReport
    write_reviews_parquet(df, path) -> Path
    load_reviews(path)              -> pandas.DataFrame   (downstream read API)
    write_profiles_passthrough(...)-> Path
    ingest(...)                     -> IngestResult       (orchestrator)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from prism import config
from prism.logging_utils import get_logger

logger = get_logger(__name__)

# Canonical column order for the normalized review table. Downstream code may
# rely on these names and dtypes.
REVIEW_COLUMNS: tuple[str, ...] = (
    "review_id",
    "hotel_id",
    "hotel_name",
    "city",
    "hotel_category",
    "rating",
    "review_date",
    "year_month",
    "review_text",
    "verified",
    "traveler_type",
)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"


# --------------------------------------------------------------------------
# Validation result types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding."""

    severity: str  # "error" | "warning"
    code: str
    message: str
    count: int = 0

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        suffix = f" (n={self.count})" if self.count else ""
        return f"[{self.severity.upper()}] {self.code}: {self.message}{suffix}"


@dataclass
class ValidationReport:
    """Aggregated validation outcome for a normalized review table."""

    n_rows: int
    n_hotels: int
    n_cities: int
    date_min: Optional[str]
    date_max: Optional[str]
    traveler_type_null_rate: float
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == _SEVERITY_ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == _SEVERITY_WARNING]

    @property
    def ok(self) -> bool:
        """True when no error-severity issues were found."""
        return len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            "Review validation report",
            f"  rows                 : {self.n_rows:,}",
            f"  hotels               : {self.n_hotels}",
            f"  cities               : {self.n_cities}",
            f"  date range           : {self.date_min} .. {self.date_max}",
            f"  traveler_type null%  : {self.traveler_type_null_rate:.1%}",
            f"  errors               : {len(self.errors)}",
            f"  warnings             : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


@dataclass
class IngestResult:
    """Return value of :func:`ingest`."""

    reviews: pd.DataFrame
    report: ValidationReport
    reviews_path: Optional[Path]
    profiles_path: Optional[Path]
    n_profiles: int


# --------------------------------------------------------------------------
# Raw loaders
# --------------------------------------------------------------------------
def _read_json_list(path: Union[str, Path], what: str) -> list[dict[str, Any]]:
    """Read a JSON file expected to contain a list of objects.

    Raises
    ------
    FileNotFoundError
        If the path does not exist, with an actionable message.
    ValueError
        If the file is not valid JSON or is not a list of objects.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{what} file not found at {p}. Place the toolkit file in "
            f"{config.RAW_DIR} (see README) or pass an explicit path."
        )
    try:
        with p.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} file at {p} is not valid JSON: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(
            f"{what} file at {p} must contain a JSON array, got {type(data).__name__}."
        )
    if data and not isinstance(data[0], dict):
        raise ValueError(
            f"{what} file at {p} must be a list of objects, got list of "
            f"{type(data[0]).__name__}."
        )
    logger.info("Loaded %d %s records from %s", len(data), what, p)
    return data


def load_raw_reviews(path: Union[str, Path, None] = None) -> list[dict[str, Any]]:
    """Load the raw hotel-review records from JSON."""
    return _read_json_list(path or config.RAW_REVIEWS_PATH, "review")


def load_raw_profiles(path: Union[str, Path, None] = None) -> list[dict[str, Any]]:
    """Load the raw user-profile records from JSON."""
    return _read_json_list(path or config.RAW_PROFILES_PATH, "profile")


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------
def _parse_city(hotel_name: pd.Series) -> pd.Series:
    """Derive the city as the text after the final comma in the hotel name.

    Hotel names follow ``"<Hotel>, <City>"`` (e.g. ``"Casa Harbour, Istanbul"``).
    Names without a comma fall back to the whole string.
    """
    parts = hotel_name.astype("string").str.rsplit(", ", n=1)
    return parts.str[-1].str.strip()


def normalize_reviews(raw: list[dict[str, Any]]) -> pd.DataFrame:
    """Turn raw review dicts into a typed, normalized DataFrame.

    Guarantees on the returned frame:
      * columns are exactly :data:`REVIEW_COLUMNS` in order,
      * ``review_date`` is ``datetime64`` (unparseable dates become ``NaT``),
      * ``year_month`` is a ``"YYYY-MM"`` string (``<NA>`` where date is NaT),
      * ``city``, ``hotel_category``, ``traveler_type`` are ``category`` dtype,
      * ``rating`` is a nullable integer, ``verified`` is boolean,
      * missing ``traveler_type`` is preserved as ``<NA>`` (not invented).

    Invalid inputs are handled defensively: a missing required column raises
    ``ValueError``; malformed individual values are coerced and surfaced later
    by :func:`validate_reviews` rather than crashing.
    """
    if not raw:
        raise ValueError("Cannot normalize an empty review list.")

    df = pd.DataFrame(raw)

    missing = [c for c in config.REQUIRED_REVIEW_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Raw reviews are missing required field(s): {missing}. "
            f"Present columns: {list(df.columns)}"
        )

    # Optional columns: create if absent so the schema is uniform.
    for col in config.OPTIONAL_REVIEW_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA

    # Types.
    df["review_id"] = df["review_id"].astype("string")
    df["hotel_id"] = df["hotel_id"].astype("string")
    df["hotel_name"] = df["hotel_name"].astype("string")
    df["review_text"] = df["review_text"].astype("string")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").astype("Int64")
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df["verified"] = df["verified"].astype("boolean")

    # Derived columns.
    df["city"] = _parse_city(df["hotel_name"]).astype("category")
    df["year_month"] = (
        df["review_date"].dt.strftime("%Y-%m").astype("string")
    )

    # Normalize empty-ish traveler types to <NA> before categorizing.
    df["traveler_type"] = (
        df["traveler_type"]
        .astype("string")
        .str.strip()
        .replace({"": pd.NA, "None": pd.NA, "nan": pd.NA})
        .astype("category")
    )
    df["hotel_category"] = df["hotel_category"].astype("string").str.strip().astype("category")

    # Reorder to the canonical contract.
    df = df.reindex(columns=list(REVIEW_COLUMNS))
    logger.info("Normalized %d reviews into %d columns", len(df), df.shape[1])
    return df


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def validate_reviews(df: pd.DataFrame, n_raw: Optional[int] = None) -> ValidationReport:
    """Run integrity and sanity checks over a normalized review table.

    Errors indicate data the pipeline cannot trust (duplicate ids, unparseable
    dates, out-of-range ratings). Warnings indicate deviations from the
    expected delivered dataset that are worth surfacing but not fatal.
    """
    issues: list[ValidationIssue] = []
    n_rows = len(df)

    # --- Errors -----------------------------------------------------------
    n_dupe = int(df["review_id"].duplicated().sum())
    if n_dupe:
        issues.append(
            ValidationIssue(
                _SEVERITY_ERROR, "duplicate_review_id",
                "Duplicate review_id values found.", n_dupe,
            )
        )

    n_null_id = int(df["review_id"].isna().sum())
    if n_null_id:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "null_review_id",
                            "review_id is null.", n_null_id)
        )

    n_bad_date = int(df["review_date"].isna().sum())
    if n_bad_date:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "unparseable_date",
                            "review_date could not be parsed.", n_bad_date)
        )

    rating = df["rating"]
    n_bad_rating = int(
        ((rating < config.RATING_MIN) | (rating > config.RATING_MAX) | rating.isna()).sum()
    )
    if n_bad_rating:
        issues.append(
            ValidationIssue(
                _SEVERITY_ERROR, "rating_out_of_range",
                f"rating outside [{config.RATING_MIN}, {config.RATING_MAX}] or null.",
                n_bad_rating,
            )
        )

    # --- Warnings ---------------------------------------------------------
    bad_cats = set(df["hotel_category"].dropna().unique()) - set(config.VALID_HOTEL_CATEGORIES)
    if bad_cats:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_hotel_category",
                            f"Unexpected hotel_category values: {sorted(bad_cats)}.")
        )

    observed_tt = set(df["traveler_type"].dropna().unique())
    bad_tt = observed_tt - set(config.VALID_TRAVELER_TYPES)
    if bad_tt:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_traveler_type",
                            f"Unexpected traveler_type values: {sorted(bad_tt)}.")
        )

    if n_raw is not None and n_raw != n_rows:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "row_count_drift",
                            f"Normalized row count {n_rows} != raw record count {n_raw}.")
        )

    if n_rows != config.EXPECTED_N_REVIEWS:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_row_count",
                            f"Row count {n_rows} != expected {config.EXPECTED_N_REVIEWS}.")
        )

    n_hotels = int(df["hotel_id"].nunique())
    if n_hotels != config.EXPECTED_N_HOTELS:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_hotel_count",
                            f"Hotel count {n_hotels} != expected {config.EXPECTED_N_HOTELS}.")
        )

    tt_null_rate = float(df["traveler_type"].isna().mean()) if n_rows else 0.0
    if abs(tt_null_rate - config.EXPECTED_TRAVELER_TYPE_NULL_RATE) > config.TRAVELER_TYPE_NULL_RATE_TOLERANCE:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "traveler_type_null_rate",
                            f"traveler_type null rate {tt_null_rate:.1%} deviates from "
                            f"expected ~{config.EXPECTED_TRAVELER_TYPE_NULL_RATE:.0%}.")
        )

    dates = df["review_date"].dropna()
    date_min = dates.min().strftime("%Y-%m-%d") if not dates.empty else None
    date_max = dates.max().strftime("%Y-%m-%d") if not dates.empty else None

    report = ValidationReport(
        n_rows=n_rows,
        n_hotels=n_hotels,
        n_cities=int(df["city"].nunique()),
        date_min=date_min,
        date_max=date_max,
        traveler_type_null_rate=tt_null_rate,
        issues=issues,
    )
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def write_reviews_parquet(
    df: pd.DataFrame, path: Union[str, Path, None] = None
) -> Path:
    """Persist the normalized review table to parquet (columnar, typed)."""
    out = Path(path or config.REVIEWS_PARQUET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Wrote %d reviews to %s", len(df), out)
    return out


def load_reviews(path: Union[str, Path, None] = None) -> pd.DataFrame:
    """Load the normalized review table. The downstream read API.

    Raises
    ------
    FileNotFoundError
        If the parquet artifact has not been produced yet (run 01_ingest).
    """
    p = Path(path or config.REVIEWS_PARQUET_PATH)
    if not p.exists():
        raise FileNotFoundError(
            f"Normalized reviews not found at {p}. Run scripts/01_ingest.py first."
        )
    df = pd.read_parquet(p)
    logger.info("Loaded %d reviews from %s", len(df), p)
    return df


def write_profiles_passthrough(
    profiles: list[dict[str, Any]], path: Union[str, Path, None] = None
) -> Path:
    """Persist raw profiles unchanged for downstream (M7) consumption."""
    out = Path(path or config.PROFILES_PASSTHROUGH_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(profiles, handle, ensure_ascii=False, indent=2)
    logger.info("Wrote %d profiles (passthrough) to %s", len(profiles), out)
    return out


def validate_profiles(profiles: list[dict[str, Any]]) -> list[ValidationIssue]:
    """Light validation of the profile records (full parsing is M7/P6)."""
    issues: list[ValidationIssue] = []
    missing_fields = [
        p.get("profile_id", "?")
        for p in profiles
        if not all(k in p for k in config.REQUIRED_PROFILE_FIELDS)
    ]
    if missing_fields:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "profile_missing_fields",
                            f"Profiles missing required fields: {missing_fields}.")
        )
    if len(profiles) != config.EXPECTED_N_PROFILES:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_profile_count",
                            f"Profile count {len(profiles)} != expected "
                            f"{config.EXPECTED_N_PROFILES}.")
        )
    return issues


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
def ingest(
    raw_reviews_path: Union[str, Path, None] = None,
    raw_profiles_path: Union[str, Path, None] = None,
    reviews_out: Union[str, Path, None] = None,
    profiles_out: Union[str, Path, None] = None,
    write: bool = True,
) -> IngestResult:
    """Full ingest: load -> normalize -> validate -> (optionally) persist.

    Parameters
    ----------
    write:
        When True, persist the reviews parquet and profiles passthrough.
    """
    config.ensure_directories()

    raw_reviews = load_raw_reviews(raw_reviews_path)
    df = normalize_reviews(raw_reviews)
    report = validate_reviews(df, n_raw=len(raw_reviews))

    profiles = load_raw_profiles(raw_profiles_path)
    profile_issues = validate_profiles(profiles)
    report.issues.extend(profile_issues)
    for issue in profile_issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)

    reviews_path: Optional[Path] = None
    profiles_path: Optional[Path] = None
    if write:
        reviews_path = write_reviews_parquet(df, reviews_out)
        profiles_path = write_profiles_passthrough(profiles, profiles_out)

    return IngestResult(
        reviews=df,
        report=report,
        reviews_path=reviews_path,
        profiles_path=profiles_path,
        n_profiles=len(profiles),
    )
