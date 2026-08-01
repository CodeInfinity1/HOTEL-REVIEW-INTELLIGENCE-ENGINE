from __future__ import annotations
from dotenv import load_dotenv
import os
from pathlib import Path
from typing import Final, Optional

load_dotenv()

PACKAGE_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = PACKAGE_DIR.parent

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DIR: Final[Path] = DATA_DIR / "processed"
CACHE_DIR: Final[Path] = DATA_DIR / "cache"
RESOURCES_DIR: Final[Path] = PACKAGE_DIR / "resources"
EVAL_DIR: Final[Path] = PROJECT_ROOT / "evaluation"
EVAL_REPORTS_DIR: Final[Path] = EVAL_DIR / "reports"

RAW_REVIEWS_FILENAME: Final[str] = "hotel_reviews.json"
RAW_PROFILES_FILENAME: Final[str] = "user_profiles.json"
RAW_REVIEWS_PATH: Final[Path] = RAW_DIR / RAW_REVIEWS_FILENAME
RAW_PROFILES_PATH: Final[Path] = RAW_DIR / RAW_PROFILES_FILENAME

REVIEWS_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "reviews.parquet"
PROFILES_PASSTHROUGH_PATH: Final[Path] = PROCESSED_DIR / "profiles_raw.json"
SENTENCE_INVENTORY_PATH: Final[Path] = PROCESSED_DIR / "sentence_inventory.csv"
ORACLE_MAP_PATH: Final[Path] = RESOURCES_DIR / "oracle_map.csv"
FORENSICS_AUDIT_MD_PATH: Final[Path] = EVAL_REPORTS_DIR / "forensics_audit.md"
FORENSICS_AUDIT_JSON_PATH: Final[Path] = EVAL_REPORTS_DIR / "forensics_audit.json"

EVIDENCE_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "evidence.parquet"

TRUST_FLAGS_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "trust_flags.parquet"

EMBEDDING_CACHE_DIR: Final[Path] = CACHE_DIR / "embeddings"
CLASSIFIER_MODEL_PATH: Final[Path] = CACHE_DIR / "classifier_model.npz"
CLASSIFIER_METRICS_PATH: Final[Path] = EVAL_REPORTS_DIR / "classifier_metrics.json"
CLASSIFIER_CONFUSION_CSV_PATH: Final[Path] = EVAL_REPORTS_DIR / "classifier_confusion_matrix.csv"
CLASSIFIER_CONFUSION_PNG_PATH: Final[Path] = EVAL_REPORTS_DIR / "classifier_confusion_matrix.png"
CLASSIFIER_REPORT_MD_PATH: Final[Path] = EVAL_REPORTS_DIR / "classifier_report.md"
CLASSIFIER_CONFIDENCE_HIST_PNG_PATH: Final[Path] = EVAL_REPORTS_DIR / "classifier_confidence_histogram.png"
CLASSIFIER_RELIABILITY_PNG_PATH: Final[Path] = EVAL_REPORTS_DIR / "classifier_reliability.png"
NOVEL_BENCHMARK_PATH: Final[Path] = RESOURCES_DIR / "novel_benchmark.json"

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
N_ASPECTS: Final[int] = len(ASPECTS)
ASPECT_SET: Final[frozenset[str]] = frozenset(ASPECTS)

ROLE_OPENER: Final[str] = "opener"
ROLE_CLOSER: Final[str] = "closer"
ROLE_ASPECT: Final[str] = "aspect"
ROLE_UNKNOWN: Final[str] = "unknown"
ROLES: Final[tuple[str, ...]] = (ROLE_OPENER, ROLE_CLOSER, ROLE_ASPECT, ROLE_UNKNOWN)

POLARITY_POSITIVE: Final[int] = 1
POLARITY_NEUTRAL: Final[int] = 0
POLARITY_NEGATIVE: Final[int] = -1
VALID_POLARITIES: Final[tuple[int, ...]] = (
    POLARITY_POSITIVE,
    POLARITY_NEUTRAL,
    POLARITY_NEGATIVE,
)

SUBTYPE_CLAIM_GAP: Final[str] = "claim_gap"
SUBTYPES: Final[tuple[str, ...]] = (SUBTYPE_CLAIM_GAP,)

SOURCE_ORACLE: Final[str] = "oracle"
SOURCE_MODEL: Final[str] = "model"
VALID_SOURCES: Final[tuple[str, ...]] = (SOURCE_ORACLE, SOURCE_MODEL)

ORACLE_CONFIDENCE: Final[float] = 1.0

SENTENCE_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"

NON_ASPECT_CLASS: Final[str] = "non_aspect"
N_CLASSES: Final[int] = N_ASPECTS * 2 + 1

RANDOM_SEED: Final[int] = 42
TEST_SPLIT_FRACTION: Final[float] = 0.20

MODEL_ASPECT_MIN_SIMILARITY: Final[float] = 0.35
MODEL_CONFIDENCE_TEMPERATURE: Final[float] = 0.10

CLASSIFIER_ACCURACY_TARGET: Final[float] = 0.99
EVIDENCE_DIFF_TARGET: Final[float] = 0.01

NOVEL_CI_Z: Final[float] = 1.96

CREDIBILITY_ALPHA: Final[float] = 0.10

CREDIBILITY_MIN_GROUP_N: Final[int] = 15

FLAG_INFLATED: Final[str] = "inflated"
FLAG_DEFLATED: Final[str] = "deflated"
FLAG_CLEAN: Final[str] = "clean"
VALID_FLAGS: Final[tuple[str, ...]] = (FLAG_INFLATED, FLAG_DEFLATED, FLAG_CLEAN)

CRED_WEIGHT_VERIFIED: Final[float] = 1.0
CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT: Final[float] = 0.85
CRED_WEIGHT_FLAGGED_DISCOUNT: Final[float] = 0.5
CRED_WEIGHT_FLOOR: Final[float] = 0.15

BELIEFS_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "beliefs.parquet"
EVENTS_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "events.parquet"
SEASONALITY_PARQUET_PATH: Final[Path] = PROCESSED_DIR / "seasonality.parquet"

ASPECT_OVERALL: Final[str] = "overall"

BELIEF_GRID_START: Final[str] = "2024-01"
BELIEF_GRID_END: Final[str] = "2025-12"

BELIEF_PRIOR_ALPHA: Final[float] = 1.0
BELIEF_PRIOR_BETA: Final[float] = 1.0
BELIEF_HALF_LIFE_MONTHS: Final[float] = 6.0
BELIEF_CI_LEVEL: Final[float] = 0.95

BELIEF_CHANGEPOINT_ALPHA: Final[float] = 0.10
BELIEF_TREND_ALPHA: Final[float] = 0.10
BELIEF_MIN_MONTHS_FOR_SCAN: Final[int] = 8

BELIEF_SEASONALITY_ALPHA: Final[float] = 0.10
BELIEF_SEASONALITY_MIN_SPREAD: Final[float] = 1.1
BELIEF_SEASONALITY_MIN_MONTH_BUCKET_N: Final[int] = 3

BELIEF_FORECAST_HORIZON_MONTHS: Final[int] = 3
BELIEF_MIN_MONTHS_FOR_FORECAST: Final[int] = 6
BELIEF_FORECAST_WIDENING_RATE: Final[float] = 0.3

EVENT_TYPE_CHANGEPOINT: Final[str] = "changepoint"
EVENT_TYPE_TREND: Final[str] = "trend"
VALID_EVENT_TYPES: Final[tuple[str, ...]] = (EVENT_TYPE_CHANGEPOINT, EVENT_TYPE_TREND)
DIRECTION_UP: Final[str] = "up"
DIRECTION_DOWN: Final[str] = "down"
VALID_DIRECTIONS: Final[tuple[str, ...]] = (DIRECTION_UP, DIRECTION_DOWN)

OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
RECOMMENDATIONS_JSON_PATH: Final[Path] = OUTPUTS_DIR / "recommendations.json"
EVIDENCE_APPENDIX_JSON_PATH: Final[Path] = OUTPUTS_DIR / "evidence_appendix.json"

DECISION_TOP_N: Final[int] = 5
DECISION_TRAVEL_MONTH_NOW: Final[str] = "now"

DECISION_LAMBDA: Final[float] = 0.25
DECISION_CATEGORY_PRIOR_BONUS: Final[float] = 0.05
DECISION_NEUTRAL_MEAN: Final[float] = 0.5
DECISION_MAX_CI_WIDTH: Final[float] = 1.0

DECISION_MIN_EVIDENCE_FOR_HARD_CONSTRAINT: Final[float] = 10.0

DECISION_CONFIDENCE_HIGH_N_EFF: Final[float] = 30.0
DECISION_CONFIDENCE_MEDIUM_N_EFF: Final[float] = 10.0
CONFIDENCE_HIGH: Final[str] = "high"
CONFIDENCE_MEDIUM: Final[str] = "medium"
CONFIDENCE_LOW: Final[str] = "low"

CONTRADICTION_TEMPORAL: Final[str] = "temporal"
CONTRADICTION_SEASONAL: Final[str] = "seasonal"
CONTRADICTION_PERSONA_VALENCE: Final[str] = "persona_valence"
CONTRADICTION_CREDIBILITY: Final[str] = "credibility"
CONTRADICTION_RESIDUAL: Final[str] = "residual"
CONTRADICTION_PERSONA_VALENCE_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("quiet", "nightlife"),
)
CONTRADICTION_PERSONA_VALENCE_LOPSIDED_LOW: Final[float] = 0.3
CONTRADICTION_PERSONA_VALENCE_LOPSIDED_HIGH: Final[float] = 0.7

PROFILES_PARSED_JSON_PATH: Final[Path] = PROCESSED_DIR / "profiles_parsed.json"

PROFILE_DIM_DISPLAY_LABELS: Final[dict[str, str]] = {
    "culture": "local_culture",
    "location": "location_central",
}

PROFILE_ASPECT_KEYWORDS: Final[tuple[tuple[str, str], ...]] = (
    ("safety-conscious", "safety"),
    ("local culture", "culture"),
    ("central, walkable", "location"),
    ("central location", "location"),
    ("central to the", "location"),
    ("near the office district", "location"),
    ("wifi", "wifi_work"),
    ("remote work", "wifi_work"),
    ("quiet", "quiet"),
    ("connecting rooms", "family"),
    ("family-friendly", "family"),
    ("with toddlers", "family"),
    ("with kids", "family"),
    (r"\bspa\b", "spa"),
    ("wellness", "spa"),
    ("attentive personal service", "service_staff"),
    ("attentive staff", "service_staff"),
    ("five-star service", "luxury"),
    ("privacy and refinement", "luxury"),
    ("world-class spa", "luxury"),
    ("nightlife", "nightlife"),
    ("social scene", "nightlife"),
    ("bars", "nightlife"),
    ("value is everything", "value"),
    ("value matters", "value"),
    ("good value", "value"),
    ("great food and local dining", "food"),
    ("on-site dining", "food"),
    ("accessibility", "accessibility"),
    ("step-free access", "accessibility"),
    ("wheelchair", "accessibility"),
    ("mobility needs", "accessibility"),
    ("beach access", "beach"),
    ("beach break", "beach"),
    ("clean, spacious rooms", "cleanliness"),
    ("spotless cleanliness", "cleanliness"),
    ("spotlessly clean", "cleanliness"),
    ("splitting costs", "value"),
)

PROFILE_HARD_CONSTRAINT_TRIGGERS: Final[tuple[str, ...]] = (
    "wheelchair", "step-free access", "mobility needs",
)
PROFILE_HARD_CONSTRAINT_ASPECT: Final[str] = "accessibility"

PROFILE_BUDGET_KEYWORDS: Final[tuple[tuple[str, str], ...]] = (
    ("tight budget", "3-star"),
    ("budget is no object", "5-star"),
    ("higher budget", "5-star"),
    ("mid-to-high budget", "4-star"),
    ("mid-range to upper budget", "4-star"),
    ("mid-range expense-account budget", "4-star"),
    ("mid-range budget", "4-star"),
)

PROFILE_DESCRIPTOR_KEYWORDS: Final[tuple[tuple[str, str], ...]] = (
    ("female traveler", "solo_female"),
    ("woman traveling alone", "solo_female"),
    ("wheelchair", "accessibility"),
    ("step-free access", "accessibility"),
    ("mobility needs", "accessibility"),
    ("honeymoon", "couple"),
    ("romantic getaway", "couple"),
    ("couple", "couple"),
    ("parents traveling", "family"),
    ("family with", "family"),
    ("family of four", "family"),
    ("bachelor", "group"),
    ("friends traveling", "group"),
    ("group of friends", "group"),
    ("road-warrior", "business"),
    ("business traveler", "business"),
    ("backpacker", "budget"),
    ("shoestring", "budget"),
    ("freelancer", "remote_worker"),
    ("digital nomad", "remote_worker"),
    ("remote worker", "remote_worker"),
    ("discerning traveler", "luxury"),
    ("high-end leisure", "luxury"),
    ("luxury traveler", "luxury"),
    ("solo", "solo"),
    ("independent solo", "solo"),
)
PROFILE_DEFAULT_DESCRIPTOR: Final[str] = "traveler"

PROFILE_ARCHETYPE_DIM_PRIORITY: Final[tuple[str, ...]] = (
    "culture", "spa", "nightlife", "food", "beach", "family", "wifi_work",
    "accessibility", "luxury", "value", "service_staff", "quiet", "location",
    "cleanliness", "safety",
)

HF_MODEL: Final[Optional[str]] = os.environ.get("HF_MODEL") or None
HF_TOKEN: Final[Optional[str]] = os.environ.get("HF_TOKEN") or None
HF_PROVIDER: Final[str] = os.environ.get("HF_PROVIDER") or "hf-inference"
HF_MAX_NEW_TOKENS: Final[int] = 120
HF_TEMPERATURE: Final[float] = 0.0
HF_TIMEOUT_SECONDS: Final[float] = 20.0

NARRATIVES_JSON_PATH: Final[Path] = CACHE_DIR / "narratives.json"

NARRATIVE_MAX_CITATIONS_PER_CLAIM: Final[int] = 5

NARRATIVE_MAX_REGENERATE_ATTEMPTS: Final[int] = 2

NARRATIVE_GENERATOR_LLM: Final[str] = "llm"
NARRATIVE_GENERATOR_FALLBACK: Final[str] = "fallback"
VALID_NARRATIVE_GENERATORS: Final[tuple[str, ...]] = (NARRATIVE_GENERATOR_LLM, NARRATIVE_GENERATOR_FALLBACK)

NARRATIVE_REASON_EVIDENCE_NOT_FOUND: Final[str] = "evidence_id_not_found"
NARRATIVE_REASON_WRONG_HOTEL: Final[str] = "evidence_id_wrong_hotel"
NARRATIVE_REASON_WRONG_ASPECT: Final[str] = "unsupported_claim_aspect_mismatch"
NARRATIVE_REASON_DUPLICATE: Final[str] = "duplicate_evidence_id"
NARRATIVE_REASON_MALFORMED: Final[str] = "malformed_evidence_reference"
NARRATIVE_REASON_POLARITY_MISMATCH: Final[str] = "polarity_mismatch"
NARRATIVE_REASON_TEXT_POLARITY_MISMATCH: Final[str] = "text_polarity_mismatch"

NARRATIVE_POSITIVE_KEYWORDS: Final[tuple[str, ...]] = (
    "excellent", "great", "clean", "friendly", "helpful", "spotless",
    "attentive", "comfortable", "impress", "love", "wonderful", "luxur",
)
NARRATIVE_NEGATIVE_KEYWORDS: Final[tuple[str, ...]] = (
    "poor", "dirty", "rude", "disappoint", "unhelpful", "noisy", "broken",
    "slow", "unclean", "problem", "issue", "avoid",
)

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

REQUIRED_PROFILE_FIELDS: Final[tuple[str, ...]] = ("profile_id", "description")

EXPECTED_N_REVIEWS: Final[int] = 50_000
EXPECTED_N_HOTELS: Final[int] = 120
EXPECTED_N_PROFILES: Final[int] = 50
EXPECTED_DATE_MIN: Final[str] = "2024-01-01"
EXPECTED_DATE_MAX: Final[str] = "2025-12-31"
EXPECTED_ORACLE_ROWS: Final[int] = 87
EXPECTED_TRAVELER_TYPE_NULL_RATE: Final[float] = 0.60
TRAVELER_TYPE_NULL_RATE_TOLERANCE: Final[float] = 0.10

EXPECTED_EVIDENCE_ROWS: Final[int] = 91_439
MAX_ASPECTS_PER_REVIEW: Final[int] = 3

SENTENCE_SPLIT_PATTERN: Final[str] = r"(?<=[.!?])\s+"

EVIDENCE_ID_DELIMITER: Final[str] = "#"

DEFAULT_LOG_LEVEL: Final[str] = "INFO"
LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATEFMT: Final[str] = "%H:%M:%S"


def ensure_directories() -> None:
    """Create every working directory if absent (idempotent)."""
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
