"""Decision engine: beliefs + profiles -> schema-exact recommendations.

Per profile: hard-constraint filter -> utility scoring -> rank -> top 5,
plus an evidence appendix. An optional LLM (prism.reasoning) may elaborate
a contradiction's deterministic tag in plain English but never touches
ranking, scoring, or the hard-constraint filter.

Public surface:
    resolve_travel_month(month)                    -> str
    dim_contribution(beliefs, hotel, aspect, w, m)  -> float
    hard_constraint_gate(beliefs, hotel, hcs, m)    -> str | None
    rank_profile(beliefs, catalog, spec, month)     -> ProfileRanking
    classify_contradiction(hotel_id, aspect, events, seasonality, trust_flags) -> str
    build_recommendation_block(spec, ranking)       -> dict
    validate_recommendation_schema(block)           -> None
    build_evidence_appendix(spec, ranking, evidence, events, seasonality, trust_flags, reasoner) -> dict
    build_decisions(...)                            -> DecisionBuildResult
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from prism import config
from prism.data_io import ValidationIssue
from prism.logging_utils import get_logger
from prism.profiles import PreferenceSpec

logger = get_logger(__name__)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"


def resolve_travel_month(month: str) -> str:
    """``"now"`` resolves to the belief grid's last month; any other value must fall within the grid."""
    resolved = config.BELIEF_GRID_END if month == config.DECISION_TRAVEL_MONTH_NOW else month
    if not (config.BELIEF_GRID_START <= resolved <= config.BELIEF_GRID_END):
        raise ValueError(
            f"travel_month {resolved!r} is outside the belief grid "
            f"({config.BELIEF_GRID_START}..{config.BELIEF_GRID_END}); forecast-horizon "
            f"months have no real posterior to score against."
        )
    return resolved


def dim_contribution(beliefs_df: pd.DataFrame, hotel_id: str, aspect: str, weight: float, month: str) -> float:
    """One weighted dim's utility term; falls back to a neutral mean and maximal uncertainty if no belief row exists."""
    return _dim_contribution_indexed(_index_beliefs(beliefs_df), hotel_id, aspect, weight, month)


def _index_beliefs(beliefs_df: pd.DataFrame) -> dict[tuple[str, str, str], Any]:
    """``(hotel_id, aspect, year_month) -> belief row``, O(1) lookup."""
    return {(row.hotel_id, row.aspect, row.year_month): row for row in beliefs_df.itertuples(index=False)}


def _dim_contribution_indexed(
    index: dict[tuple[str, str, str], Any], hotel_id: str, aspect: str, weight: float, month: str
) -> float:
    row = index.get((hotel_id, aspect, month))
    if row is None:
        mean, width = config.DECISION_NEUTRAL_MEAN, config.DECISION_MAX_CI_WIDTH
    else:
        mean, width = row.post_mean, row.ci_high - row.ci_low
    return weight * (mean - config.DECISION_LAMBDA * width)


def _hard_constraint_gate_indexed(
    index: dict[tuple[str, str, str], Any], hotel_id: str, hard_constraints: tuple[str, ...], month: str
) -> Optional[str]:
    for aspect in hard_constraints:
        row = index.get((hotel_id, aspect, month))
        if row is None:
            return f"insufficient evidence on {aspect} (no mentions at {month})"
        if row.n_eff < config.DECISION_MIN_EVIDENCE_FOR_HARD_CONSTRAINT:
            return (
                f"insufficient evidence on {aspect} "
                f"(effective n={row.n_eff:.1f}, CI {row.ci_low:.2f}-{row.ci_high:.2f})"
            )
    return None


def hard_constraint_gate(
    beliefs_df: pd.DataFrame, hotel_id: str, hard_constraints: tuple[str, ...], month: str
) -> Optional[str]:
    """``None`` if every hard-constraint aspect clears the evidence floor; otherwise the first failing aspect's exclusion reason."""
    return _hard_constraint_gate_indexed(_index_beliefs(beliefs_df), hotel_id, hard_constraints, month)


def confidence_badge(n_eff: float) -> str:
    """Plain-English uncertainty badge bucketed on effective evidence count."""
    if n_eff >= config.DECISION_CONFIDENCE_HIGH_N_EFF:
        return config.CONFIDENCE_HIGH
    if n_eff >= config.DECISION_CONFIDENCE_MEDIUM_N_EFF:
        return config.CONFIDENCE_MEDIUM
    return config.CONFIDENCE_LOW


@dataclass
class UtilityResult:
    hotel_id: str
    score: float
    fit_components: dict[str, float]
    n_eff_overall: float


def _compute_utility_indexed(
    index: dict[tuple[str, str, str], Any], hotel_id: str, hotel_category: str, spec: PreferenceSpec, month: str
) -> UtilityResult:
    fit_components = {
        aspect: _dim_contribution_indexed(index, hotel_id, aspect, weight, month)
        for aspect, weight in spec.weights.items()
    }
    score = sum(fit_components.values())
    if spec.category_prior is not None and hotel_category == spec.category_prior:
        score += config.DECISION_CATEGORY_PRIOR_BONUS
    overall_row = index.get((hotel_id, config.ASPECT_OVERALL, month))
    n_eff_overall = overall_row.n_eff if overall_row is not None else 0.0
    return UtilityResult(hotel_id=hotel_id, score=score, fit_components=fit_components, n_eff_overall=n_eff_overall)


@dataclass
class RankedHotel:
    hotel_id: str
    hotel_name: str
    hotel_category: str
    utility: UtilityResult


@dataclass
class ProfileRanking:
    profile_id: str
    ranked: list[RankedHotel]
    exclusions: list[dict[str, str]]


def _hotel_catalog(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """One row per hotel_id: (hotel_id, hotel_name, hotel_category)."""
    return reviews_df[["hotel_id", "hotel_name", "hotel_category"]].drop_duplicates(subset="hotel_id")


def rank_profile(
    beliefs_df: pd.DataFrame,
    catalog: pd.DataFrame,
    spec: PreferenceSpec,
    month: str,
    top_n: int = config.DECISION_TOP_N,
    beliefs_index: Optional[dict[tuple[str, str, str], Any]] = None,
) -> ProfileRanking:
    """Filter (hard constraints) -> score -> deterministic tie-break -> top N."""
    index = beliefs_index if beliefs_index is not None else _index_beliefs(beliefs_df)
    candidates: list[RankedHotel] = []
    exclusions: list[dict[str, str]] = []
    for row in catalog.itertuples(index=False):
        reason = _hard_constraint_gate_indexed(index, row.hotel_id, spec.hard_constraints, month)
        if reason is not None:
            exclusions.append({"hotel_id": row.hotel_id, "reason": reason})
            continue
        utility = _compute_utility_indexed(index, row.hotel_id, row.hotel_category, spec, month)
        candidates.append(RankedHotel(row.hotel_id, row.hotel_name, row.hotel_category, utility))

    candidates.sort(key=lambda c: (-c.utility.score, -c.utility.n_eff_overall, c.hotel_id))
    exclusions.sort(key=lambda e: e["hotel_id"])
    return ProfileRanking(profile_id=spec.profile_id, ranked=candidates[:top_n], exclusions=exclusions)


class SchemaValidationError(ValueError):
    """Raised on any deviation from the mandated recommendation schema."""


_TOP_LEVEL_KEYS = ("profile_id", "archetype", "desired_dims", "top_hotels")
_TOP_HOTEL_KEYS = ("rank", "hotel_id", "hotel_name", "hotel_category", "score")


def build_recommendation_block(spec: PreferenceSpec, ranking: ProfileRanking) -> dict[str, Any]:
    """Build the schema-exact recommendation block for one profile."""
    return {
        "profile_id": spec.profile_id,
        "archetype": spec.archetype,
        "desired_dims": list(spec.desired_dims),
        "top_hotels": [
            {
                "rank": i,
                "hotel_id": hotel.hotel_id,
                "hotel_name": hotel.hotel_name,
                "hotel_category": hotel.hotel_category,
                "score": round(float(hotel.utility.score), 3),
            }
            for i, hotel in enumerate(ranking.ranked, start=1)
        ],
    }


def validate_recommendation_schema(block: dict[str, Any]) -> None:
    """Validates ``block`` against the mandated schema; raises SchemaValidationError on any deviation."""
    extra = set(block) - set(_TOP_LEVEL_KEYS)
    if extra:
        raise SchemaValidationError(f"Unexpected top-level key(s): {sorted(extra)}.")
    missing = [k for k in _TOP_LEVEL_KEYS if k not in block]
    if missing:
        raise SchemaValidationError(f"Missing top-level key(s): {missing}.")

    if not isinstance(block["profile_id"], str) or not isinstance(block["archetype"], str):
        raise SchemaValidationError("profile_id and archetype must be strings.")
    if not isinstance(block["desired_dims"], list) or not all(isinstance(d, str) for d in block["desired_dims"]):
        raise SchemaValidationError("desired_dims must be a list of strings.")

    top_hotels = block["top_hotels"]
    if not isinstance(top_hotels, list) or len(top_hotels) != config.DECISION_TOP_N:
        raise SchemaValidationError(f"top_hotels must be a list of exactly {config.DECISION_TOP_N} entries.")

    for entry in top_hotels:
        extra_entry = set(entry) - set(_TOP_HOTEL_KEYS)
        if extra_entry:
            raise SchemaValidationError(f"Unexpected top_hotels key(s): {sorted(extra_entry)}.")
        missing_entry = [k for k in _TOP_HOTEL_KEYS if k not in entry]
        if missing_entry:
            raise SchemaValidationError(f"top_hotels entry missing key(s): {missing_entry}.")
        if not isinstance(entry["rank"], int) or isinstance(entry["rank"], bool):
            raise SchemaValidationError("rank must be an int.")
        if not isinstance(entry["hotel_id"], str) or not isinstance(entry["hotel_name"], str):
            raise SchemaValidationError("hotel_id and hotel_name must be strings.")
        if entry["hotel_category"] not in config.VALID_HOTEL_CATEGORIES:
            raise SchemaValidationError(f"hotel_category {entry['hotel_category']!r} outside {config.VALID_HOTEL_CATEGORIES}.")
        if not isinstance(entry["score"], (int, float)) or isinstance(entry["score"], bool):
            raise SchemaValidationError("score must be numeric.")

    ranks = [e["rank"] for e in top_hotels]
    if ranks != list(range(1, config.DECISION_TOP_N + 1)):
        raise SchemaValidationError(f"rank must be 1..{config.DECISION_TOP_N} in order, got {ranks}.")


def _index_evidence(evidence_df: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    """``(hotel_id, aspect) -> sub-frame``, O(1) lookup."""
    return {key: sub for key, sub in evidence_df.groupby(["hotel_id", "aspect"], sort=False, observed=True)}


def _has_mixed_evidence_indexed(evidence_index: dict[tuple[str, str], pd.DataFrame], hotel_id: str, aspect: str) -> bool:
    sub = evidence_index.get((hotel_id, aspect))
    if sub is None:
        return False
    polarities = set(sub["polarity"].unique())
    return 1 in polarities and -1 in polarities


def has_mixed_evidence(evidence_df: pd.DataFrame, hotel_id: str, aspect: str) -> bool:
    """True if this (hotel, aspect) has at least one positive and one negative evidence row."""
    return _has_mixed_evidence_indexed(_index_evidence(evidence_df), hotel_id, aspect)


def _is_lopsided_indexed(beliefs_index: dict[tuple[str, str, str], Any], hotel_id: str, aspect: str, month: str) -> bool:
    row = beliefs_index.get((hotel_id, aspect, month))
    if row is None:
        return False
    return (
        row.post_mean <= config.CONTRADICTION_PERSONA_VALENCE_LOPSIDED_LOW
        or row.post_mean >= config.CONTRADICTION_PERSONA_VALENCE_LOPSIDED_HIGH
    )


def _classify_contradiction_indexed(
    hotel_id: str,
    aspect: str,
    beliefs_index: dict[tuple[str, str, str], Any],
    events_df: pd.DataFrame,
    seasonality_df: pd.DataFrame,
    trust_flags_df: pd.DataFrame,
    month: str,
) -> str:
    """Walk the taxonomy in order: temporal -> seasonal -> persona-valence ->
    credibility -> residual. The first applicable cause wins."""
    if ((events_df["hotel_id"] == hotel_id) & (events_df["aspect"] == aspect)).any():
        return config.CONTRADICTION_TEMPORAL

    sig = seasonality_df[
        (seasonality_df["hotel_id"] == hotel_id) & (seasonality_df["aspect"] == aspect)
        & seasonality_df.get("significant", False)
    ]
    if len(sig):
        return config.CONTRADICTION_SEASONAL

    for pair in config.CONTRADICTION_PERSONA_VALENCE_PAIRS:
        if aspect in pair:
            other = pair[1] if pair[0] == aspect else pair[0]
            if _is_lopsided_indexed(beliefs_index, hotel_id, other, month):
                return config.CONTRADICTION_PERSONA_VALENCE

    flag_rows = trust_flags_df[trust_flags_df["hotel_id"] == hotel_id]
    if len(flag_rows) and flag_rows.iloc[0]["flag"] != config.FLAG_CLEAN:
        return config.CONTRADICTION_CREDIBILITY

    return config.CONTRADICTION_RESIDUAL


def classify_contradiction(
    hotel_id: str,
    aspect: str,
    beliefs_df: pd.DataFrame,
    events_df: pd.DataFrame,
    seasonality_df: pd.DataFrame,
    trust_flags_df: pd.DataFrame,
    month: str = config.BELIEF_GRID_END,
) -> str:
    """Walk the taxonomy in order: temporal -> seasonal -> persona-valence ->
    credibility -> residual. The first applicable cause wins."""
    return _classify_contradiction_indexed(
        hotel_id, aspect, _index_beliefs(beliefs_df), events_df, seasonality_df, trust_flags_df, month,
    )


def _condition_notes(hotel_id: str, aspect: str, events_df: pd.DataFrame, seasonality_df: pd.DataFrame) -> list[str]:
    """Plain-English conditions: an active decline/improvement, or a
    significant best/worst calendar month."""
    notes: list[str] = []
    events = events_df[(events_df["hotel_id"] == hotel_id) & (events_df["aspect"] == aspect)]
    for event in events.to_dict("records"):
        verb = "declining" if event["direction"] == config.DIRECTION_DOWN else "improving"
        notes.append(f"{aspect}: {verb} since {event['at_month']}")

    sig = seasonality_df[
        (seasonality_df["hotel_id"] == hotel_id) & (seasonality_df["aspect"] == aspect)
        & seasonality_df.get("significant", False)
    ]
    if len(sig):
        best = sig.loc[sig["effect"].idxmax()]
        worst = sig.loc[sig["effect"].idxmin()]
        if best["month_of_year"] != worst["month_of_year"]:
            notes.append(
                f"{aspect}: best in month {int(best['month_of_year'])}, worst in month {int(worst['month_of_year'])}"
            )
    return notes


def _cited_evidence_ids_indexed(
    evidence_index: dict[tuple[str, str], pd.DataFrame], hotel_id: str, aspects: set[str]
) -> list[str]:
    ids: list[str] = []
    for aspect in aspects:
        sub = evidence_index.get((hotel_id, aspect))
        if sub is not None:
            ids.extend(sub["evidence_id"].tolist())
    return sorted(ids)


def build_evidence_appendix(
    spec: PreferenceSpec,
    ranking: ProfileRanking,
    evidence_df: pd.DataFrame,
    beliefs_df: pd.DataFrame,
    events_df: pd.DataFrame,
    seasonality_df: pd.DataFrame,
    trust_flags_df: pd.DataFrame,
    month: str,
    reasoner: Optional[Any] = None,
    evidence_index: Optional[dict[tuple[str, str], pd.DataFrame]] = None,
    beliefs_index: Optional[dict[tuple[str, str, str], Any]] = None,
) -> dict[str, Any]:
    """Per-profile appendix: fit components, confidence, conditions, contradiction taxonomy, cited evidence ids, and exclusions."""
    from prism.reasoning import explain_contradiction

    dim_aspects = set(spec.weights) | set(spec.hard_constraints)
    evidence_index = evidence_index if evidence_index is not None else _index_evidence(evidence_df)
    beliefs_index = beliefs_index if beliefs_index is not None else _index_beliefs(beliefs_df)
    hotels: dict[str, Any] = {}

    for hotel in ranking.ranked:
        fit_components = {k: round(v, 4) for k, v in hotel.utility.fit_components.items()}
        n_effs = [
            row.n_eff for aspect in spec.weights
            if (row := beliefs_index.get((hotel.hotel_id, aspect, month))) is not None
        ]
        confidence = confidence_badge(min(n_effs)) if n_effs else config.CONFIDENCE_LOW

        conditions: list[str] = []
        contradiction_notes: list[dict[str, Any]] = []
        for aspect in sorted(dim_aspects):
            conditions.extend(_condition_notes(hotel.hotel_id, aspect, events_df, seasonality_df))
            if _has_mixed_evidence_indexed(evidence_index, hotel.hotel_id, aspect):
                tag = _classify_contradiction_indexed(
                    hotel.hotel_id, aspect, beliefs_index, events_df, seasonality_df, trust_flags_df, month,
                )
                aspect_sub = evidence_index.get((hotel.hotel_id, aspect))
                aspect_evidence = (
                    aspect_sub[["evidence_id", "polarity", "review_date"]].to_dict("records")
                    if aspect_sub is not None else []
                )
                llm_note = explain_contradiction(reasoner, hotel.hotel_id, aspect, tag, aspect_evidence)
                contradiction_notes.append({"aspect": aspect, "tag": tag, "llm_note": llm_note})

        hotels[hotel.hotel_id] = {
            "fit_components": fit_components,
            "confidence": confidence,
            "conditions": conditions,
            "contradiction_notes": contradiction_notes,
            "evidence_ids": _cited_evidence_ids_indexed(evidence_index, hotel.hotel_id, dim_aspects),
        }

    return {"hotels": hotels, "exclusions": ranking.exclusions}


@dataclass
class DecisionValidationReport:
    n_profiles: int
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
            "Decision validation report",
            f"  profiles : {self.n_profiles}",
            f"  errors   : {len(self.errors)}",
            f"  warnings : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


def validate_decisions(recommendations: list[dict[str, Any]]) -> DecisionValidationReport:
    """Schema-validate every recommendation block and check profile_id
    uniqueness across the batch."""
    issues: list[ValidationIssue] = []

    n_schema_errors = 0
    for block in recommendations:
        try:
            validate_recommendation_schema(block)
        except SchemaValidationError as exc:
            n_schema_errors += 1
            issues.append(
                ValidationIssue(_SEVERITY_ERROR, "schema_violation", f"{block.get('profile_id')}: {exc}")
            )
    if n_schema_errors:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "schema_violations_total", "Recommendation(s) failed schema validation.", n_schema_errors)
        )

    ids = [b["profile_id"] for b in recommendations]
    n_dupe = len(ids) - len(set(ids))
    if n_dupe:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "duplicate_profile_id", "Duplicate profile_id.", n_dupe))

    if len(recommendations) != config.EXPECTED_N_PROFILES:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "unexpected_profile_count",
                            f"Expected {config.EXPECTED_N_PROFILES} profiles, got {len(recommendations)}.")
        )

    report = DecisionValidationReport(n_profiles=len(recommendations), issues=issues)
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


def write_recommendations(recommendations: list[dict[str, Any]], path: Union[str, Path, None] = None) -> Path:
    out = Path(path or config.RECOMMENDATIONS_JSON_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(recommendations, key=lambda b: b["profile_id"])
    out.write_text(json.dumps(ordered, indent=2, sort_keys=False) + "\n")
    logger.info("Wrote %d recommendations to %s", len(ordered), out)
    return out


def write_evidence_appendix(appendix: dict[str, Any], path: Union[str, Path, None] = None) -> Path:
    out = Path(path or config.EVIDENCE_APPENDIX_JSON_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = dict(sorted(appendix.items()))
    out.write_text(json.dumps(ordered, indent=2, sort_keys=False) + "\n")
    logger.info("Wrote evidence appendix for %d profiles to %s", len(ordered), out)
    return out


class DecisionIntegrityError(RuntimeError):
    """Raised when recommendations violate a hard invariant."""

    def __init__(self, report: DecisionValidationReport) -> None:
        self.report = report
        super().__init__(
            f"Decisions failed {len(report.errors)} integrity check(s): "
            + "; ".join(i.code for i in report.errors)
        )


@dataclass
class DecisionBuildResult:
    recommendations: list[dict[str, Any]]
    evidence_appendix: dict[str, Any]
    report: DecisionValidationReport
    recommendations_path: Optional[Path]
    appendix_path: Optional[Path]


_UNSET = object()


def build_decisions(
    specs: Optional[list[PreferenceSpec]] = None,
    specs_path: Union[str, Path, None] = None,
    reviews: Optional[pd.DataFrame] = None,
    evidence: Optional[pd.DataFrame] = None,
    beliefs: Optional[pd.DataFrame] = None,
    events: Optional[pd.DataFrame] = None,
    seasonality: Optional[pd.DataFrame] = None,
    trust_flags: Optional[pd.DataFrame] = None,
    travel_month: str = config.DECISION_TRAVEL_MONTH_NOW,
    reasoner: Any = _UNSET,
    recommendations_out: Union[str, Path, None] = None,
    appendix_out: Union[str, Path, None] = None,
    write: bool = True,
    strict: bool = True,
) -> DecisionBuildResult:
    """Full decision-engine build: profiles + beliefs -> schema-exact recommendations + evidence appendix."""
    config.ensure_directories()

    from prism import credibility as credibility_mod
    from prism import data_io
    from prism import evidence as evidence_mod
    from prism import beliefs as beliefs_mod
    from prism import profiles as profiles_mod
    from prism import reasoning as reasoning_mod

    if specs is None:
        try:
            specs = profiles_mod.load_profiles_parsed(specs_path)
        except FileNotFoundError:
            logger.info("No committed profiles_parsed.json found; parsing raw profiles on the fly.")
            specs = profiles_mod.build_profiles(records_path=specs_path, write=False).specs

    reviews_df = reviews if reviews is not None else data_io.load_reviews()
    evidence_df = evidence if evidence is not None else evidence_mod.load_evidence()
    beliefs_df = beliefs if beliefs is not None else beliefs_mod.load_beliefs()
    events_df = events if events is not None else beliefs_mod.load_events()
    seasonality_df = seasonality if seasonality is not None else beliefs_mod.load_seasonality()
    trust_flags_df = trust_flags if trust_flags is not None else credibility_mod.load_trust_flags()
    active_reasoner = reasoning_mod.build_reasoner() if reasoner is _UNSET else reasoner

    month = resolve_travel_month(travel_month)
    catalog = _hotel_catalog(reviews_df)
    beliefs_index = _index_beliefs(beliefs_df)
    evidence_index = _index_evidence(evidence_df)

    recommendations: list[dict[str, Any]] = []
    evidence_appendix: dict[str, Any] = {}
    for spec in specs:
        ranking = rank_profile(beliefs_df, catalog, spec, month, beliefs_index=beliefs_index)
        recommendations.append(build_recommendation_block(spec, ranking))
        evidence_appendix[spec.profile_id] = build_evidence_appendix(
            spec, ranking, evidence_df, beliefs_df, events_df, seasonality_df, trust_flags_df, month,
            reasoner=active_reasoner, evidence_index=evidence_index, beliefs_index=beliefs_index,
        )

    report = validate_decisions(recommendations)
    if not report.ok and strict:
        raise DecisionIntegrityError(report)

    written_rec_path: Optional[Path] = None
    written_appendix_path: Optional[Path] = None
    if write:
        written_rec_path = write_recommendations(recommendations, recommendations_out)
        written_appendix_path = write_evidence_appendix(evidence_appendix, appendix_out)

    return DecisionBuildResult(
        recommendations=recommendations,
        evidence_appendix=evidence_appendix,
        report=report,
        recommendations_path=written_rec_path,
        appendix_path=written_appendix_path,
    )
