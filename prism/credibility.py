"""Credibility layer: per-hotel trust flags (inflated/deflated/clean) + per-review evidence weights.

Public surface:
    compute_trust_flags(reviews)              -> pandas.DataFrame (pure)
    apply_credibility_weights(evidence, tf)   -> pandas.DataFrame (pure)
    validate_trust_flags(trust_flags)         -> TrustFlagsValidationReport
    write_trust_flags_parquet(df, path)       -> Path
    load_trust_flags(path)                    -> pandas.DataFrame (downstream read API)
    build_credibility(...)                    -> CredibilityBuildResult (orchestrator)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from scipy import stats

from prism import config, data_io
from prism import evidence as evidence_mod
from prism.data_io import ValidationIssue
from prism.logging_utils import get_logger

logger = get_logger(__name__)

TRUST_FLAGS_COLUMNS: tuple[str, ...] = (
    "hotel_id",
    "n_verified",
    "n_unverified",
    "rating_gap_signed",
    "p_value",
    "flag",
)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"


def _verification_gap(verified: pd.Series, unverified: pd.Series) -> tuple[float, float]:
    """Return ``(signed_gap, p_value)`` for one hotel's rating groups; NaN p_value means untested."""
    n_v, n_u = len(verified), len(unverified)
    gap = float(unverified.mean() - verified.mean()) if n_v and n_u else 0.0
    untestable = n_v < config.CREDIBILITY_MIN_GROUP_N or n_u < config.CREDIBILITY_MIN_GROUP_N
    if untestable or gap == 0.0:
        return gap, float("nan")

    alternative = "greater" if gap > 0 else "less"
    try:
        _, p_value = stats.mannwhitneyu(unverified, verified, alternative=alternative)
    except ValueError:
        return gap, float("nan")
    return gap, float(p_value)


def _classify(gap: float, p_value: float) -> str:
    if pd.isna(p_value) or p_value >= config.CREDIBILITY_ALPHA:
        return config.FLAG_CLEAN
    return config.FLAG_INFLATED if gap > 0 else config.FLAG_DEFLATED


def compute_trust_flags(reviews: pd.DataFrame) -> pd.DataFrame:
    """Per hotel: verified-vs-unverified rating gap, its significance, and a flag."""
    missing = [c for c in ("hotel_id", "rating", "verified") if c not in reviews.columns]
    if missing:
        raise ValueError(
            f"Reviews frame is missing required column(s) {missing}; expected the "
            f"normalized table from prism.data_io.load_reviews()."
        )

    n_null_hotel_id = int(reviews["hotel_id"].isna().sum())
    if n_null_hotel_id:
        raise ValueError(
            f"Reviews frame has {n_null_hotel_id} row(s) with null hotel_id; "
            f"trust flags cannot be grouped for them. Fix the input upstream "
            f"(see prism.data_io.validate_reviews) before calling compute_trust_flags."
        )

    rows = []
    for hotel_id, group in reviews.groupby("hotel_id", observed=True):
        verified_mask = group["verified"].astype("boolean").fillna(False)
        verified = group.loc[verified_mask, "rating"].dropna().astype(float)
        unverified = group.loc[~verified_mask, "rating"].dropna().astype(float)
        gap, p_value = _verification_gap(verified, unverified)
        rows.append(
            {
                "hotel_id": hotel_id,
                "n_verified": len(verified),
                "n_unverified": len(unverified),
                "rating_gap_signed": gap,
                "p_value": p_value,
                "flag": _classify(gap, p_value),
            }
        )

    df = pd.DataFrame(rows, columns=TRUST_FLAGS_COLUMNS).sort_values("hotel_id").reset_index(drop=True)
    df["hotel_id"] = df["hotel_id"].astype("string")
    df["n_verified"] = df["n_verified"].astype("int64")
    df["n_unverified"] = df["n_unverified"].astype("int64")
    df["rating_gap_signed"] = df["rating_gap_signed"].astype("float64")
    df["p_value"] = df["p_value"].astype("float64")
    df["flag"] = df["flag"].astype("category")
    logger.info(
        "Computed trust flags for %d hotels (%d inflated, %d deflated, %d clean).",
        len(df),
        int((df["flag"] == config.FLAG_INFLATED).sum()),
        int((df["flag"] == config.FLAG_DEFLATED).sum()),
        int((df["flag"] == config.FLAG_CLEAN).sum()),
    )
    return df


def apply_credibility_weights(evidence_df: pd.DataFrame, trust_flags: pd.DataFrame) -> pd.DataFrame:
    """Add a ``cred_weight`` column to an evidence table."""
    flagged_hotels = set(
        trust_flags.loc[trust_flags["flag"].astype("string") != config.FLAG_CLEAN, "hotel_id"].astype("string")
    )

    out = evidence_df.copy()
    is_verified = out["verified"].astype("boolean").fillna(False)
    is_flagged = out["hotel_id"].astype("string").isin(flagged_hotels)

    weight = pd.Series(config.CRED_WEIGHT_BASE_UNVERIFIED_DISCOUNT, index=out.index, dtype="float64")
    weight = weight.mask(is_flagged, weight * config.CRED_WEIGHT_FLAGGED_DISCOUNT)
    weight = weight.mask(is_verified, config.CRED_WEIGHT_VERIFIED)
    weight = weight.clip(lower=config.CRED_WEIGHT_FLOOR)

    out["cred_weight"] = weight
    return out


@dataclass
class TrustFlagsValidationReport:
    """Aggregated validation outcome for a trust-flags table."""

    n_hotels: int
    flag_counts: dict[str, int]
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == _SEVERITY_ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == _SEVERITY_WARNING]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            "Trust-flags validation report",
            f"  hotels               : {self.n_hotels}",
            f"  flag counts          : {self.flag_counts}",
            f"  errors               : {len(self.errors)}",
            f"  warnings             : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


class CredibilityIntegrityError(RuntimeError):
    """Raised when built trust flags violate a hard invariant."""

    def __init__(self, report: TrustFlagsValidationReport) -> None:
        self.report = report
        super().__init__(
            f"Trust flags failed {len(report.errors)} integrity check(s): "
            + "; ".join(i.code for i in report.errors)
        )


def validate_trust_flags(trust_flags: pd.DataFrame) -> TrustFlagsValidationReport:
    """Run schema and invariant checks over a trust-flags table."""
    issues: list[ValidationIssue] = []

    missing_cols = [c for c in TRUST_FLAGS_COLUMNS if c not in trust_flags.columns]
    if missing_cols:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "missing_columns",
                            f"Trust flags missing required column(s): {missing_cols}.")
        )
        return TrustFlagsValidationReport(n_hotels=len(trust_flags), flag_counts={}, issues=issues)

    n_null_id = int(trust_flags["hotel_id"].isna().sum())
    if n_null_id:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "null_hotel_id", "hotel_id is null.", n_null_id))

    n_dupe = int(trust_flags["hotel_id"].duplicated().sum())
    if n_dupe:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "duplicate_hotel_id", "Duplicate hotel_id values.", n_dupe)
        )

    flag_str = trust_flags["flag"].astype("string")
    n_null_flag = int(flag_str.isna().sum())
    if n_null_flag:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "null_flag", "flag is null.", n_null_flag))
    bad_flags = set(flag_str.dropna().unique()) - set(config.VALID_FLAGS)
    if bad_flags:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_flag",
                            f"flag values outside {list(config.VALID_FLAGS)}: {sorted(bad_flags)}.")
        )

    p = pd.to_numeric(trust_flags["p_value"], errors="coerce")
    n_bad_p = int(((p < 0.0) | (p > 1.0)).sum())
    if n_bad_p:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_p_value", "p_value outside [0, 1].", n_bad_p)
        )

    n_null_counts = int(trust_flags["n_verified"].isna().sum() + trust_flags["n_unverified"].isna().sum())
    if n_null_counts:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "null_sample_count", "n_verified/n_unverified is null.", n_null_counts)
        )
    n_neg_counts = int(((trust_flags["n_verified"] < 0) | (trust_flags["n_unverified"] < 0)).sum())
    if n_neg_counts:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "negative_sample_count", "n_verified/n_unverified negative.", n_neg_counts)
        )

    flag_counts = {f: int((flag_str == f).sum()) for f in config.VALID_FLAGS}
    if len(trust_flags) and flag_counts.get(config.FLAG_CLEAN, 0) < 0.5 * len(trust_flags):
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unusually_low_clean_share",
                            f"Only {flag_counts.get(config.FLAG_CLEAN, 0)}/{len(trust_flags)} "
                            f"hotels are clean; expected a majority.")
        )

    report = TrustFlagsValidationReport(n_hotels=len(trust_flags), flag_counts=flag_counts, issues=issues)
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


def write_trust_flags_parquet(df: pd.DataFrame, path: Union[str, Path, None] = None) -> Path:
    """Persist the trust-flags table to parquet (columnar, typed)."""
    out = Path(path or config.TRUST_FLAGS_PARQUET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Wrote %d trust-flag rows to %s", len(df), out)
    return out


def load_trust_flags(path: Union[str, Path, None] = None) -> pd.DataFrame:
    """Load the canonical trust-flags table."""
    p = Path(path or config.TRUST_FLAGS_PARQUET_PATH)
    if not p.exists():
        raise FileNotFoundError(
            f"Trust flags not found at {p}. Run scripts/05_credibility.py first."
        )
    df = pd.read_parquet(p)
    logger.info("Loaded %d trust-flag rows from %s", len(df), p)
    return df


@dataclass
class CredibilityBuildResult:
    """Return value of :func:`build_credibility`."""

    trust_flags: pd.DataFrame
    evidence: pd.DataFrame
    report: TrustFlagsValidationReport
    trust_flags_path: Optional[Path]
    evidence_path: Optional[Path]


def build_credibility(
    reviews: Optional[pd.DataFrame] = None,
    evidence: Optional[pd.DataFrame] = None,
    reviews_path: Union[str, Path, None] = None,
    evidence_path: Union[str, Path, None] = None,
    trust_flags_out: Union[str, Path, None] = None,
    evidence_out: Union[str, Path, None] = None,
    write: bool = True,
    strict: bool = True,
) -> CredibilityBuildResult:
    """Full credibility build: reviews -> trust flags -> weighted evidence."""
    config.ensure_directories()

    reviews_df = reviews if reviews is not None else data_io.load_reviews(reviews_path)
    evidence_df = evidence if evidence is not None else evidence_mod.load_evidence(evidence_path)

    trust_flags = compute_trust_flags(reviews_df)
    report = validate_trust_flags(trust_flags)
    if not report.ok and strict:
        raise CredibilityIntegrityError(report)

    weighted_evidence = apply_credibility_weights(evidence_df, trust_flags)

    trust_flags_path: Optional[Path] = None
    written_evidence_path: Optional[Path] = None
    if write:
        trust_flags_path = write_trust_flags_parquet(trust_flags, trust_flags_out)
        written_evidence_path = evidence_mod.write_evidence_parquet(weighted_evidence, evidence_out)

    return CredibilityBuildResult(
        trust_flags=trust_flags,
        evidence=weighted_evidence,
        report=report,
        trust_flags_path=trust_flags_path,
        evidence_path=written_evidence_path,
    )
