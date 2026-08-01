"""Profile parser: free-text profile descriptions -> structured
:class:`PreferenceSpec`. Deterministic, rule-based keyword parsing (not an LLM call).

Public surface:
    parse_profile(record)            -> PreferenceSpec
    parse_profiles(records)          -> list[PreferenceSpec]
    dim_display_label(aspect)        -> str
    validate_profiles(specs)         -> ProfilesValidationReport
    write_profiles_parsed(specs, path) / load_profiles_parsed(path)
    build_profiles(...)              -> ProfilesBuildResult (orchestrator)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from prism import config
from prism.data_io import ValidationIssue
from prism.logging_utils import get_logger

logger = get_logger(__name__)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"
_WEIGHT_SUM_TOLERANCE = 1e-6


@dataclass
class PreferenceSpec:
    """One profile's parsed preferences, consumed by decision.py."""

    profile_id: str
    archetype: str
    desired_dims: tuple[str, ...]
    weights: dict[str, float]
    hard_constraints: tuple[str, ...]
    category_prior: Optional[str]
    source_text: str


def dim_display_label(aspect: str) -> str:
    """Human-readable ``desired_dims`` token for a canonical aspect."""
    return config.PROFILE_DIM_DISPLAY_LABELS.get(aspect, aspect)


def _keyword_matches(keyword: str, text: str) -> bool:
    """A rule keyword is either a ``\\b``-wrapped regex or a plain substring."""
    if keyword.startswith(r"\b"):
        return re.search(keyword, text) is not None
    return keyword in text


def _match_first(text: str, keywords: tuple[tuple[str, str], ...], default: Optional[str] = None) -> Optional[str]:
    for keyword, tag in keywords:
        if _keyword_matches(keyword, text):
            return tag
    return default


def parse_profile(record: dict[str, Any]) -> PreferenceSpec:
    """Parse one raw ``{profile_id, description}`` record; raises ``ValueError`` if no aspect keyword matches."""
    profile_id = record["profile_id"]
    text = record["description"].lower()

    dims: list[str] = []
    for keyword, aspect in config.PROFILE_ASPECT_KEYWORDS:
        if aspect not in dims and _keyword_matches(keyword, text):
            dims.append(aspect)

    if not dims:
        raise ValueError(f"Profile {profile_id!r} matched no known aspect keyword: {record['description']!r}")

    hard_accessibility = any(t in text for t in config.PROFILE_HARD_CONSTRAINT_TRIGGERS)
    hard_constraints = (config.PROFILE_HARD_CONSTRAINT_ASPECT,) if hard_accessibility else ()

    weighted_dims = [d for d in dims if d not in hard_constraints]
    weight = 1.0 / len(weighted_dims) if weighted_dims else 0.0
    weights = {d: weight for d in weighted_dims}

    category_prior = _match_first(text, config.PROFILE_BUDGET_KEYWORDS)
    descriptor = _match_first(text, config.PROFILE_DESCRIPTOR_KEYWORDS, default=config.PROFILE_DEFAULT_DESCRIPTOR)
    theme = next((a for a in config.PROFILE_ARCHETYPE_DIM_PRIORITY if a in dims), dims[0])
    archetype = f"{descriptor}_{theme}" if descriptor != theme else f"{descriptor}_traveler"

    return PreferenceSpec(
        profile_id=profile_id,
        archetype=archetype,
        desired_dims=tuple(dim_display_label(d) for d in dims),
        weights=weights,
        hard_constraints=hard_constraints,
        category_prior=category_prior,
        source_text=record["description"],
    )


def parse_profiles(records: list[dict[str, Any]]) -> list[PreferenceSpec]:
    """Parse every record; preserves input order."""
    specs = [parse_profile(r) for r in records]
    logger.info("Parsed %d profiles.", len(specs))
    return specs


@dataclass
class ProfilesValidationReport:
    n_profiles: int
    n_hard_constraints: int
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
            "Profiles validation report",
            f"  profiles          : {self.n_profiles}",
            f"  hard constraints  : {self.n_hard_constraints}",
            f"  errors            : {len(self.errors)}",
            f"  warnings          : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


def validate_profiles(specs: list[PreferenceSpec]) -> ProfilesValidationReport:
    """Schema and invariant checks over a list of parsed profiles."""
    issues: list[ValidationIssue] = []

    seen_ids: set[str] = set()
    n_dupe = 0
    for spec in specs:
        if spec.profile_id in seen_ids:
            n_dupe += 1
        seen_ids.add(spec.profile_id)
    if n_dupe:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "duplicate_profile_id", "Duplicate profile_id.", n_dupe))

    n_empty_dims = sum(1 for s in specs if not s.desired_dims)
    if n_empty_dims:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "empty_desired_dims", "desired_dims is empty.", n_empty_dims))

    bad_weight_aspects = {
        aspect for s in specs for aspect in s.weights if aspect not in config.ASPECT_SET
    }
    if bad_weight_aspects:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_weight_aspect",
                            f"weights key(s) outside the 15-aspect vocabulary: {sorted(bad_weight_aspects)}.")
        )

    n_unnormalized = sum(
        1 for s in specs if s.weights and abs(sum(s.weights.values()) - 1.0) > _WEIGHT_SUM_TOLERANCE
    )
    if n_unnormalized:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "weights_not_normalized",
                            "Non-empty weights do not sum to 1.0.", n_unnormalized)
        )

    n_double_counted = sum(
        1 for s in specs if set(s.weights) & set(s.hard_constraints)
    )
    if n_double_counted:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "hard_constraint_also_weighted",
                            "A hard-constraint aspect also appears in weights.", n_double_counted)
        )

    bad_hard_constraints = {
        aspect for s in specs for aspect in s.hard_constraints if aspect not in config.ASPECT_SET
    }
    if bad_hard_constraints:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_hard_constraint",
                            f"hard_constraints outside the 15-aspect vocabulary: {sorted(bad_hard_constraints)}.")
        )

    bad_priors = {
        s.category_prior for s in specs
        if s.category_prior is not None and s.category_prior not in config.VALID_HOTEL_CATEGORIES
    }
    if bad_priors:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_category_prior",
                            f"category_prior outside {list(config.VALID_HOTEL_CATEGORIES)}: {sorted(bad_priors)}.")
        )

    if len(specs) != config.EXPECTED_N_PROFILES:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_profile_count",
                            f"Expected {config.EXPECTED_N_PROFILES} profiles, got {len(specs)}.")
        )

    n_hard = sum(1 for s in specs if s.hard_constraints)
    report = ProfilesValidationReport(n_profiles=len(specs), n_hard_constraints=n_hard, issues=issues)
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


def _spec_to_dict(spec: PreferenceSpec) -> dict[str, Any]:
    return {
        "profile_id": spec.profile_id,
        "archetype": spec.archetype,
        "desired_dims": list(spec.desired_dims),
        "weights": dict(sorted(spec.weights.items())),
        "hard_constraints": list(spec.hard_constraints),
        "category_prior": spec.category_prior,
        "source_text": spec.source_text,
    }


def _dict_to_spec(d: dict[str, Any]) -> PreferenceSpec:
    return PreferenceSpec(
        profile_id=d["profile_id"],
        archetype=d["archetype"],
        desired_dims=tuple(d["desired_dims"]),
        weights=dict(d["weights"]),
        hard_constraints=tuple(d["hard_constraints"]),
        category_prior=d["category_prior"],
        source_text=d["source_text"],
    )


def write_profiles_parsed(specs: list[PreferenceSpec], path: Union[str, Path, None] = None) -> Path:
    """Write the parsed-profiles cache, sorted by profile_id for deterministic output."""
    out = Path(path or config.PROFILES_PARSED_JSON_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(specs, key=lambda s: s.profile_id)
    out.write_text(json.dumps([_spec_to_dict(s) for s in ordered], indent=2) + "\n")
    logger.info("Wrote %d parsed profiles to %s", len(ordered), out)
    return out


def load_profiles_parsed(path: Union[str, Path, None] = None) -> list[PreferenceSpec]:
    p = Path(path or config.PROFILES_PARSED_JSON_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Parsed profiles not found at {p}. Run scripts/07_parse_profiles.py first.")
    records = json.loads(p.read_text())
    specs = [_dict_to_spec(d) for d in records]
    logger.info("Loaded %d parsed profiles from %s", len(specs), p)
    return specs


class ProfilesIntegrityError(RuntimeError):
    """Raised when parsed profiles violate a hard invariant."""

    def __init__(self, report: ProfilesValidationReport) -> None:
        self.report = report
        super().__init__(
            f"Profiles failed {len(report.errors)} integrity check(s): "
            + "; ".join(i.code for i in report.errors)
        )


@dataclass
class ProfilesBuildResult:
    specs: list[PreferenceSpec]
    report: ProfilesValidationReport
    output_path: Optional[Path]


def build_profiles(
    records: Optional[list[dict[str, Any]]] = None,
    records_path: Union[str, Path, None] = None,
    output_path: Union[str, Path, None] = None,
    write: bool = True,
    strict: bool = True,
) -> ProfilesBuildResult:
    """Full profile-parser build: raw profiles -> validated PreferenceSpecs."""
    config.ensure_directories()

    from prism import data_io

    raw_records = records if records is not None else data_io.load_raw_profiles(records_path)

    specs = parse_profiles(raw_records)
    report = validate_profiles(specs)
    if not report.ok and strict:
        raise ProfilesIntegrityError(report)

    written_path: Optional[Path] = None
    if write:
        written_path = write_profiles_parsed(specs, output_path)

    return ProfilesBuildResult(specs=specs, report=report, output_path=written_path)
