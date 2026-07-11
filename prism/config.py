"""Central configuration for PRISM.

Single source of truth for:
  * filesystem layout (paths to raw inputs and processed artifacts),
  * controlled vocabularies (aspects, roles, polarity, subtypes),
  * the raw review schema and its valid value domains,
  * dataset invariants used for soft validation,
  * text-processing and logging settings.

No other module may hard-code a path, threshold, or vocabulary term. Import
the constant from here instead. This keeps later phases (evidence, beliefs,
decision) mechanically consistent with the data foundation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------
# Filesystem layout. All paths are derived from this file's location so the
# project is relocatable and works both installed and as a source checkout.
# --------------------------------------------------------------------------
PACKAGE_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = PACKAGE_DIR.parent

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DIR: Final[Path] = DATA_DIR / "processed"
CACHE_DIR: Final[Path] = DATA_DIR / "cache"
RESOURCES_DIR: Final[Path] = PACKAGE_DIR / "resources"
EVAL_DIR: Final[Path] = PROJECT_ROOT / "evaluation"
EVAL_REPORTS_DIR: Final[Path] = EVAL_DIR / "reports"

# Raw inputs, exactly as delivered in the hackathon toolkit.
RAW_REVIEWS_FILENAME: Final[str] = "hotel_reviews.json"
RAW_PROFILES_FILENAME: Final[str] = "user_profiles.json"
RAW_REVIEWS_PATH: Final[Path] = RAW_DIR / RAW_REVIEWS_FILENAME
RAW_PROFILES_PATH: Final[Path] = RAW_DIR / RAW_PROFILES_FILENAME

# Phase P1 artifacts.
REVIEWS_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "reviews.parquet"
PROFILES_PASSTHROUGH_PATH: Final[Path] = PROCESSED_DIR / "profiles_raw.json"
SENTENCE_INVENTORY_PATH: Final[Path] = PROCESSED_DIR / "sentence_inventory.csv"
ORACLE_MAP_PATH: Final[Path] = RESOURCES_DIR / "oracle_map.csv"
FORENSICS_AUDIT_MD_PATH: Final[Path] = EVAL_REPORTS_DIR / "forensics_audit.md"
FORENSICS_AUDIT_JSON_PATH: Final[Path] = EVAL_REPORTS_DIR / "forensics_audit.json"

# --------------------------------------------------------------------------
# Controlled vocabularies. The 15 aspects are the axes along which every
# hotel is later scored. Order is stable and load-bearing for reporting.
# --------------------------------------------------------------------------
ASPECTS: Final[tuple[str, ...]] = (
    "cleanliness",
    "service_staff",
    "luxury",
    "wifi_work",
    "spa",
    "nightlife",
    "culture",
    "location",
    "safety",
    "quiet",
    "family",
    "food",
    "value",
    "accessibility",
    "beach",
)
N_ASPECTS: Final[int] = len(ASPECTS)  # 15
ASPECT_SET: Final[frozenset[str]] = frozenset(ASPECTS)

# Sentence roles produced by the forensic decomposition.
ROLE_OPENER: Final[str] = "opener"
ROLE_CLOSER: Final[str] = "closer"
ROLE_ASPECT: Final[str] = "aspect"
ROLE_UNKNOWN: Final[str] = "unknown"
ROLES: Final[tuple[str, ...]] = (ROLE_OPENER, ROLE_CLOSER, ROLE_ASPECT, ROLE_UNKNOWN)

# Polarity. Only aspect-role sentences contribute to the rating-driving sum;
# opener/closer polarity is descriptive and is never summed (see forensics).
POLARITY_POSITIVE: Final[int] = 1
POLARITY_NEUTRAL: Final[int] = 0
POLARITY_NEGATIVE: Final[int] = -1
VALID_POLARITIES: Final[tuple[int, ...]] = (
    POLARITY_POSITIVE,
    POLARITY_NEUTRAL,
    POLARITY_NEGATIVE,
)

# Optional subtype flag. "claim_gap" marks marketing-claim-vs-reality
# sentences (e.g. "not 'on the beach' as advertised").
SUBTYPE_CLAIM_GAP: Final[str] = "claim_gap"
SUBTYPES: Final[tuple[str, ...]] = (SUBTYPE_CLAIM_GAP,)

# --------------------------------------------------------------------------
# Raw review schema and valid value domains.
# --------------------------------------------------------------------------
REQUIRED_REVIEW_FIELDS: Final[tuple[str, ...]] = (
    "review_id",
    "hotel_id",
    "hotel_name",
    "hotel_category",
    "rating",
    "review_date",
    "review_text",
    "verified",
)
OPTIONAL_REVIEW_FIELDS: Final[tuple[str, ...]] = ("traveler_type",)

VALID_HOTEL_CATEGORIES: Final[tuple[str, ...]] = ("3-star", "4-star", "5-star")
VALID_TRAVELER_TYPES: Final[tuple[str, ...]] = (
    "solo",
    "family",
    "leisure",
    "couple",
    "business",
    "group",
)
RATING_MIN: Final[int] = 1
RATING_MAX: Final[int] = 5

# Profiles schema.
REQUIRED_PROFILE_FIELDS: Final[tuple[str, ...]] = ("profile_id", "description")

# --------------------------------------------------------------------------
# Dataset invariants. These describe the delivered dataset and are used for
# soft validation (warnings, not hard failures) so the pipeline still runs if
# a future dataset differs, while surfacing anything unexpected.
# --------------------------------------------------------------------------
EXPECTED_N_REVIEWS: Final[int] = 50_000
EXPECTED_N_HOTELS: Final[int] = 120
EXPECTED_N_PROFILES: Final[int] = 50
EXPECTED_DATE_MIN: Final[str] = "2024-01-01"
EXPECTED_DATE_MAX: Final[str] = "2025-12-31"
EXPECTED_ORACLE_ROWS: Final[int] = 87
EXPECTED_TRAVELER_TYPE_NULL_RATE: Final[float] = 0.60  # ~60% of reviews unlabeled
TRAVELER_TYPE_NULL_RATE_TOLERANCE: Final[float] = 0.10

# --------------------------------------------------------------------------
# Text processing. Sentences terminate on '.', '!' or '?' followed by
# whitespace. The templates embed em-dashes and single quotes mid-sentence,
# which this pattern must not split on.
# --------------------------------------------------------------------------
SENTENCE_SPLIT_PATTERN: Final[str] = r"(?<=[.!?])\s+"

# --------------------------------------------------------------------------
# Logging.
# --------------------------------------------------------------------------
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATEFMT: Final[str] = "%H:%M:%S"


def ensure_directories() -> None:
    """Create every working directory if absent. Idempotent and safe to call
    from any entry point before writing artifacts."""
    for directory in (
        DATA_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        CACHE_DIR,
        RESOURCES_DIR,
        EVAL_DIR,
        EVAL_REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
