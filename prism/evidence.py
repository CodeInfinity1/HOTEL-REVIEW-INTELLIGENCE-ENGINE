"""Evidence layer: builds the canonical evidence store (one row per aspect-role sentence).

Public surface:
    BackendLabel                              — one classified sentence
    ExtractionBackend                         — the classify(...) protocol
    OracleBackend(oracle)                     — the Phase P2 backend
    make_backend(name, oracle=None)           -> ExtractionBackend
    build_evidence(backend, ...)              -> EvidenceBuildResult (orchestrator)
    extract_evidence(reviews, backend)        -> pandas.DataFrame (pure)
    validate_evidence(evidence, reviews)      -> EvidenceValidationReport
    write_evidence_parquet(df, path)          -> Path
    load_evidence(path)                       -> pandas.DataFrame (downstream read API)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Union

import pandas as pd

from prism import config, data_io, forensics
from prism.data_io import ValidationIssue
from prism.logging_utils import get_logger

logger = get_logger(__name__)

EVIDENCE_COLUMNS: tuple[str, ...] = (
    "evidence_id",
    "review_id",
    "hotel_id",
    "sentence_idx",
    "sentence_text",
    "aspect",
    "polarity",
    "subtype",
    "review_date",
    "year_month",
    "verified",
    "traveler_type",
    "source",
    "backend_confidence",
)

_REVIEW_META_COLUMNS: tuple[str, ...] = (
    "review_id",
    "hotel_id",
    "review_date",
    "year_month",
    "verified",
    "traveler_type",
)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"


@dataclass(frozen=True)
class BackendLabel:
    """A single sentence classified by an extraction backend."""

    role: str
    aspect: Optional[str]
    polarity: int
    confidence: float
    subtype: Optional[str] = None


class ExtractionBackend(Protocol):
    """Anything that can label sentences can build evidence."""

    name: str

    def classify(self, sentences: list[str]) -> list[BackendLabel]:
        """Return one :class:`BackendLabel` per input sentence, in order."""
        ...


class OracleBackend:
    """Phase P2 backend: exact template matching via the forensic oracle."""

    name: str = config.SOURCE_ORACLE

    def __init__(self, oracle: forensics.Oracle) -> None:
        self._oracle = oracle

    def classify(self, sentences: list[str]) -> list[BackendLabel]:
        labels: list[BackendLabel] = []
        for sentence in sentences:
            tag = forensics.tag_sentence(sentence, self._oracle)
            labels.append(
                BackendLabel(
                    role=tag.role,
                    aspect=tag.aspect,
                    polarity=tag.polarity,
                    confidence=config.ORACLE_CONFIDENCE,
                    subtype=tag.subtype,
                )
            )
        return labels


def make_backend(
    name: str, oracle: Optional[forensics.Oracle] = None
) -> ExtractionBackend:
    """Construct an extraction backend by name ("oracle" or "model")."""
    if name == config.SOURCE_ORACLE:
        return OracleBackend(oracle if oracle is not None else forensics.load_oracle())
    if name == config.SOURCE_MODEL:
        from prism import classifier

        return classifier.load_model_backend()
    raise ValueError(
        f"Unknown backend {name!r}. Valid backends: {list(config.VALID_SOURCES)}."
    )


class EvidenceIntegrityError(RuntimeError):
    """Raised when built evidence violates a hard invariant."""

    def __init__(self, report: "EvidenceValidationReport") -> None:
        self.report = report
        super().__init__(
            f"Evidence failed {len(report.errors)} integrity check(s): "
            + "; ".join(i.code for i in report.errors)
        )


@dataclass
class EvidenceValidationReport:
    """Aggregated validation outcome for an evidence table."""

    n_rows: int
    n_reviews_total: int
    n_reviews_covered: int
    aspect_per_review_dist: dict[int, int]
    per_aspect_counts: dict[str, int]
    polarity_counts: dict[int, int]
    n_claim_gap: int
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
        dist = ", ".join(
            f"{k}:{self.aspect_per_review_dist[k]:,}"
            for k in sorted(self.aspect_per_review_dist)
        )
        lines = [
            "Evidence validation report",
            f"  rows                 : {self.n_rows:,}",
            f"  reviews covered      : {self.n_reviews_covered:,} / {self.n_reviews_total:,}",
            f"  aspects per review   : {{{dist}}}",
            f"  claim_gap rows       : {self.n_claim_gap:,}",
            f"  errors               : {len(self.errors)}",
            f"  warnings             : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


@dataclass
class EvidenceBuildResult:
    """Return value of :func:`build_evidence`."""

    evidence: pd.DataFrame
    report: EvidenceValidationReport
    evidence_path: Optional[Path]
    backend: str


def _empty_evidence_frame() -> pd.DataFrame:
    """A zero-row evidence frame."""
    return _coerce_dtypes(pd.DataFrame({c: [] for c in EVIDENCE_COLUMNS}))


def _coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the canonical evidence dtypes and column order."""
    df = df.reindex(columns=list(EVIDENCE_COLUMNS))
    df["evidence_id"] = df["evidence_id"].astype("string")
    df["review_id"] = df["review_id"].astype("string")
    df["hotel_id"] = df["hotel_id"].astype("string")
    df["sentence_idx"] = df["sentence_idx"].astype("int64")
    df["sentence_text"] = df["sentence_text"].astype("string")
    df["aspect"] = df["aspect"].astype("category")
    df["polarity"] = df["polarity"].astype("int64")
    df["subtype"] = df["subtype"].astype("category")
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df["year_month"] = df["year_month"].astype("string")
    df["verified"] = df["verified"].astype("boolean")
    df["traveler_type"] = df["traveler_type"].astype("category")
    df["source"] = df["source"].astype("category")
    df["backend_confidence"] = df["backend_confidence"].astype("float64")
    return df


def extract_evidence(
    reviews: pd.DataFrame, backend: ExtractionBackend
) -> pd.DataFrame:
    """Decompose every review and emit one row per aspect-role sentence."""
    missing = [c for c in _REVIEW_META_COLUMNS if c not in reviews.columns]
    if missing:
        raise ValueError(
            f"Reviews frame is missing required column(s) {missing}; expected the "
            f"normalized table from prism.data_io.load_reviews()."
        )

    review_ids: list[Optional[str]] = []
    sentence_indices: list[int] = []
    sentence_texts: list[str] = []
    for row in reviews.itertuples(index=False):
        for idx, sentence in enumerate(forensics.split_sentences(row.review_text)):
            review_ids.append(row.review_id)
            sentence_indices.append(idx)
            sentence_texts.append(sentence)

    if not sentence_texts:
        logger.warning("No sentences found in %d reviews; evidence is empty.", len(reviews))
        return _empty_evidence_frame()

    unique_sentences = list(dict.fromkeys(sentence_texts))
    unique_labels = backend.classify(unique_sentences)
    if len(unique_labels) != len(unique_sentences):
        raise ValueError(
            f"Backend {backend.name!r} returned {len(unique_labels)} labels for "
            f"{len(unique_sentences)} sentences; classify() must be 1:1 and ordered."
        )
    label_by_sentence = dict(zip(unique_sentences, unique_labels))
    labels = [label_by_sentence[sentence] for sentence in sentence_texts]

    flat = pd.DataFrame(
        {
            "review_id": review_ids,
            "sentence_idx": sentence_indices,
            "sentence_text": sentence_texts,
            "role": [lab.role for lab in labels],
            "aspect": [lab.aspect for lab in labels],
            "polarity": [lab.polarity for lab in labels],
            "subtype": [lab.subtype for lab in labels],
            "backend_confidence": [lab.confidence for lab in labels],
        }
    )

    aspect_rows = flat[flat["role"] == config.ROLE_ASPECT].drop(columns=["role"])
    if aspect_rows.empty:
        logger.warning("Backend produced no aspect-role sentences; evidence is empty.")
        return _empty_evidence_frame()

    meta = reviews.loc[:, list(_REVIEW_META_COLUMNS)].astype({"review_id": "string"})
    aspect_rows = aspect_rows.astype({"review_id": "string"})
    evidence = aspect_rows.merge(meta, on="review_id", how="left")

    delimiter = config.EVIDENCE_ID_DELIMITER
    evidence["evidence_id"] = (
        evidence["review_id"].astype("string")
        + delimiter
        + evidence["sentence_idx"].astype("string")
    )
    evidence["source"] = backend.name

    evidence = _coerce_dtypes(evidence)
    logger.info(
        "Extracted %d evidence rows from %d reviews (backend=%s).",
        len(evidence), len(reviews), backend.name,
    )
    return evidence


def validate_evidence(
    evidence: pd.DataFrame, reviews: Optional[pd.DataFrame] = None
) -> EvidenceValidationReport:
    """Run integrity, schema, and distribution checks over an evidence table."""
    issues: list[ValidationIssue] = []
    n_rows = len(evidence)

    missing_cols = [c for c in EVIDENCE_COLUMNS if c not in evidence.columns]
    if missing_cols:
        issues.append(
            ValidationIssue(
                _SEVERITY_ERROR, "missing_columns",
                f"Evidence is missing required column(s): {missing_cols}.",
            )
        )
        return EvidenceValidationReport(
            n_rows=n_rows, n_reviews_total=0 if reviews is None else len(reviews),
            n_reviews_covered=0, aspect_per_review_dist={}, per_aspect_counts={},
            polarity_counts={}, n_claim_gap=0, issues=issues,
        )

    for col in ("evidence_id", "review_id", "hotel_id", "sentence_text"):
        n_null = int(evidence[col].isna().sum())
        if n_null:
            issues.append(
                ValidationIssue(_SEVERITY_ERROR, f"null_{col}",
                                f"{col} is null.", n_null)
            )

    n_bad_idx = int((evidence["sentence_idx"].isna() | (evidence["sentence_idx"] < 0)).sum())
    if n_bad_idx:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_sentence_idx",
                            "sentence_idx is null or negative.", n_bad_idx)
        )

    n_dupe = int(evidence["evidence_id"].duplicated().sum())
    if n_dupe:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "duplicate_evidence_id",
                            "Duplicate evidence_id values found.", n_dupe)
        )

    aspect_str = evidence["aspect"].astype("string")
    n_missing_aspect = int(aspect_str.isna().sum())
    if n_missing_aspect:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "missing_aspect",
                            "aspect label is null on an evidence row.", n_missing_aspect)
        )
    bad_aspects = set(aspect_str.dropna().unique()) - set(config.ASPECT_SET)
    if bad_aspects:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_aspect",
                            f"aspect values outside the controlled vocabulary: "
                            f"{sorted(bad_aspects)}.")
        )

    polarity = pd.to_numeric(evidence["polarity"], errors="coerce")
    n_missing_pol = int(polarity.isna().sum())
    if n_missing_pol:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "missing_polarity",
                            "polarity is null or non-numeric.", n_missing_pol)
        )
    aspect_polarities = (config.POLARITY_POSITIVE, config.POLARITY_NEGATIVE)
    bad_pol = set(int(p) for p in polarity.dropna().unique()) - set(aspect_polarities)
    if bad_pol:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_polarity",
                            f"aspect polarity must be one of {list(aspect_polarities)} "
                            f"(never neutral); found {sorted(bad_pol)}.")
        )

    subtype_str = evidence["subtype"].astype("string")
    bad_subtypes = set(subtype_str.dropna().unique()) - set(config.SUBTYPES)
    if bad_subtypes:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_subtype",
                            f"subtype values outside {list(config.SUBTYPES)}: "
                            f"{sorted(bad_subtypes)}.")
        )

    bad_sources = set(evidence["source"].astype("string").dropna().unique()) - set(config.VALID_SOURCES)
    if bad_sources:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_source",
                            f"source values outside {list(config.VALID_SOURCES)}: "
                            f"{sorted(bad_sources)}.")
        )
    conf = pd.to_numeric(evidence["backend_confidence"], errors="coerce")
    n_bad_conf = int((conf.isna() | (conf < 0.0) | (conf > 1.0)).sum())
    if n_bad_conf:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_backend_confidence",
                            "backend_confidence is null or outside [0, 1].", n_bad_conf)
        )

    n_reviews_total = 0
    if reviews is not None:
        n_reviews_total = len(reviews)
        review_ids = set(reviews["review_id"].astype("string").dropna())
        ev_review_ids = evidence["review_id"].astype("string")
        orphan_mask = ~ev_review_ids.isin(review_ids)
        n_orphans = int(orphan_mask.sum())
        if n_orphans:
            issues.append(
                ValidationIssue(_SEVERITY_ERROR, "orphan_review_reference",
                                "evidence review_id not present in reviews.", n_orphans)
            )
        if "hotel_id" in reviews.columns:
            ref = reviews.loc[:, ["review_id", "hotel_id"]].copy()
            ref["review_id"] = ref["review_id"].astype("string")
            ref["hotel_id"] = ref["hotel_id"].astype("string")
            joined = evidence.loc[:, ["review_id", "hotel_id"]].copy()
            joined["review_id"] = joined["review_id"].astype("string")
            joined["hotel_id"] = joined["hotel_id"].astype("string")
            merged = joined.merge(ref, on="review_id", how="left", suffixes=("", "_ref"))
            mismatch = merged["hotel_id"].ne(merged["hotel_id_ref"]) & merged["hotel_id_ref"].notna()
            n_mismatch = int(mismatch.sum())
            if n_mismatch:
                issues.append(
                    ValidationIssue(_SEVERITY_ERROR, "hotel_id_mismatch",
                                    "evidence hotel_id disagrees with the review.", n_mismatch)
                )

    per_review = evidence.groupby("review_id", observed=True).size()
    aspect_per_review_dist = {int(k): int(v) for k, v in per_review.value_counts().items()}
    n_reviews_covered = int(per_review.shape[0])

    over_max = {k: v for k, v in aspect_per_review_dist.items() if k > config.MAX_ASPECTS_PER_REVIEW}
    if over_max:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "aspects_per_review_over_max",
                            f"{sum(over_max.values())} review(s) exceed "
                            f"{config.MAX_ASPECTS_PER_REVIEW} aspects: {over_max}.")
        )

    if reviews is not None and n_reviews_covered < n_reviews_total:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "reviews_without_evidence",
                            f"{n_reviews_total - n_reviews_covered} review(s) produced "
                            f"no evidence rows.")
        )

    per_aspect_counts = {
        a: int((aspect_str == a).sum()) for a in config.ASPECTS
    }
    empty_aspects = [a for a, c in per_aspect_counts.items() if c == 0]
    if empty_aspects:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "aspect_without_evidence",
                            f"Aspect(s) with zero evidence rows: {empty_aspects}.")
        )

    if n_rows != config.EXPECTED_EVIDENCE_ROWS:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_evidence_row_count",
                            f"Row count {n_rows:,} != expected "
                            f"{config.EXPECTED_EVIDENCE_ROWS:,}.")
        )

    polarity_counts = {int(k): int(v) for k, v in polarity.dropna().astype(int).value_counts().items()}
    n_claim_gap = int((subtype_str == config.SUBTYPE_CLAIM_GAP).sum())

    report = EvidenceValidationReport(
        n_rows=n_rows,
        n_reviews_total=n_reviews_total,
        n_reviews_covered=n_reviews_covered,
        aspect_per_review_dist=aspect_per_review_dist,
        per_aspect_counts=per_aspect_counts,
        polarity_counts=polarity_counts,
        n_claim_gap=n_claim_gap,
        issues=issues,
    )
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


def write_evidence_parquet(
    df: pd.DataFrame, path: Union[str, Path, None] = None
) -> Path:
    """Persist the evidence table to parquet (columnar, typed)."""
    out = Path(path or config.EVIDENCE_PARQUET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Wrote %d evidence rows to %s", len(df), out)
    return out


def load_evidence(path: Union[str, Path, None] = None) -> pd.DataFrame:
    """Load the canonical evidence table."""
    p = Path(path or config.EVIDENCE_PARQUET_PATH)
    if not p.exists():
        raise FileNotFoundError(
            f"Evidence store not found at {p}. Run scripts/03_extract.py first."
        )
    df = pd.read_parquet(p)
    logger.info("Loaded %d evidence rows from %s", len(df), p)
    return df


def build_evidence(
    backend: ExtractionBackend,
    reviews: Optional[pd.DataFrame] = None,
    reviews_path: Union[str, Path, None] = None,
    evidence_out: Union[str, Path, None] = None,
    write: bool = True,
    strict: bool = True,
) -> EvidenceBuildResult:
    """Full evidence build: load reviews -> extract -> validate -> persist."""
    config.ensure_directories()

    reviews_df = reviews if reviews is not None else data_io.load_reviews(reviews_path)
    evidence = extract_evidence(reviews_df, backend)
    report = validate_evidence(evidence, reviews_df)

    if not report.ok and strict:
        raise EvidenceIntegrityError(report)

    evidence_path: Optional[Path] = None
    if write:
        evidence_path = write_evidence_parquet(evidence, evidence_out)

    return EvidenceBuildResult(
        evidence=evidence,
        report=report,
        evidence_path=evidence_path,
        backend=backend.name,
    )
