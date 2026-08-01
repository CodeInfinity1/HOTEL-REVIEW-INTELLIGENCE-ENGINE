"""Narrative layer + citation verifier: per (profile, top-5 hotel) card, one
claim per profile-relevant aspect, citing evidence computed from
`evidence.parquet` before any reasoner runs; an optional LLM only rewords an
already-decided claim, never choosing evidence or polarity. `verify_card` is
an independent, deterministic re-check of every card against `evidence.parquet`.

Public surface:
    compute_narrative_claims(evidence_df, hotel_id, aspects) -> list[Claim]
    render_fallback_text(hotel_name, claim)                  -> str
    build_claim_prompt(hotel_name, claim)                    -> str
    generate_claim_text(reasoner, hotel_name, claim)         -> (str, str)
    build_card(profile_id, hotel_id, hotel_name, claims)      -> dict
    verify_card(card, evidence_df)                            -> VerificationResult
    compute_narratives(...)                                   -> list[dict]
    validate_narratives(cards)                                -> NarrativeValidationReport
    write_narratives(cards, path) / load_narratives(path)
    build_narratives(...)                                     -> NarrativeBuildResult (orchestrator)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from prism import config
from prism.data_io import ValidationIssue
from prism.logging_utils import get_logger
from prism.profiles import PreferenceSpec, dim_display_label

logger = get_logger(__name__)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"

_CITATION_PATTERN = re.compile(
    r"\b[A-Z]\d+" + re.escape(config.EVIDENCE_ID_DELIMITER) + r"\d+\b"
)


@dataclass
class Claim:
    aspect: str
    polarity: int
    evidence_ids: list[str]
    review_dates: list[str]


def compute_narrative_claims(
    evidence_df: pd.DataFrame,
    hotel_id: str,
    aspects: set[str],
    allowed_evidence_ids: Optional[set[str]] = None,
    evidence_index: Optional[dict[tuple[str, str], pd.DataFrame]] = None,
) -> list[Claim]:
    """One :class:`Claim` per aspect with evidence, citing a capped, deterministic sample; polarity derives from the cited rows only."""
    claims: list[Claim] = []
    for aspect in sorted(aspects):
        if evidence_index is not None:
            sub = evidence_index.get((hotel_id, aspect))
            if sub is None:
                continue
        else:
            sub = evidence_df[(evidence_df["hotel_id"] == hotel_id) & (evidence_df["aspect"] == aspect)]
            if sub.empty:
                continue
        if allowed_evidence_ids is not None:
            sub = sub[sub["evidence_id"].isin(allowed_evidence_ids)]
            if sub.empty:
                continue
        ordered = sub.sort_values(["review_date", "evidence_id"], ascending=[False, True])
        top = ordered.head(config.NARRATIVE_MAX_CITATIONS_PER_CLAIM)
        polarity = 1 if top["polarity"].sum() >= 0 else -1
        claims.append(
            Claim(
                aspect=aspect,
                polarity=polarity,
                evidence_ids=top["evidence_id"].tolist(),
                review_dates=top["review_date"].tolist(),
            )
        )
    return claims


def render_fallback_text(hotel_name: str, claim: Claim) -> str:
    """Deterministic, zero-LLM claim text; verifiable by construction."""
    label = dim_display_label(claim.aspect)
    n = len(claim.evidence_ids)
    if claim.polarity >= 0:
        return f"Guests consistently praised {hotel_name}'s {label}, citing {n} recent mentions."
    return f"Guests raised recurring concerns about {hotel_name}'s {label}, citing {n} recent mentions."


_PROMPT_TEMPLATE = (
    "Hotel {hotel_name}, aspect '{aspect}'. This aspect's evidence is {polarity_word} "
    "({n} mentions):\n{evidence_lines}\n"
    "In one sentence, describe this for a traveler using only the evidence above. "
    "Do not introduce any evidence id other than the ones listed."
)


def build_claim_prompt(hotel_name: str, claim: Claim) -> str:
    """Pure, deterministic prompt; contains only `evidence_id`/`review_date`, never raw review text."""
    ordered = sorted(zip(claim.evidence_ids, claim.review_dates))
    evidence_lines = "\n".join(f"  - {eid}: date={date}" for eid, date in ordered)
    polarity_word = "positive" if claim.polarity >= 0 else "negative"
    return _PROMPT_TEMPLATE.format(
        hotel_name=hotel_name, aspect=claim.aspect, polarity_word=polarity_word,
        n=len(claim.evidence_ids), evidence_lines=evidence_lines,
    )


def _scan_text_for_foreign_citations(text: str, allowed_ids: list[str]) -> bool:
    """True if `text` cites an evidence-id-shaped token outside `allowed_ids`."""
    found = set(_CITATION_PATTERN.findall(text))
    return bool(found - set(allowed_ids))


def _infer_text_polarity(text: str) -> int:
    """Keyword-heuristic sentiment: +1/-1 for a confident single-direction match, else 0."""
    lowered = text.lower()
    negative_hits = [kw for kw in config.NARRATIVE_NEGATIVE_KEYWORDS if kw in lowered]
    positive_hits = [
        kw for kw in config.NARRATIVE_POSITIVE_KEYWORDS
        if kw in lowered and not any(kw in neg for neg in negative_hits)
    ]
    if positive_hits and not negative_hits:
        return 1
    if negative_hits and not positive_hits:
        return -1
    return 0


def generate_claim_text(reasoner: Optional[Any], hotel_name: str, claim: Claim) -> tuple[str, str]:
    """Returns `(text, generator)`; falls back to a deterministic rendering if the LLM is unavailable, rejected, or exhausted. Never raises."""
    if reasoner is not None:
        for attempt in range(config.NARRATIVE_MAX_REGENERATE_ATTEMPTS):
            try:
                text = (reasoner.generate(build_claim_prompt(hotel_name, claim)) or "").strip()
            except Exception as exc:
                logger.warning(
                    "LLM narrative call failed for %s/%s (attempt %d): %s: %s",
                    hotel_name, claim.aspect, attempt + 1, type(exc).__name__, exc,
                )
                continue
            if not text:
                continue
            if _scan_text_for_foreign_citations(text, claim.evidence_ids):
                logger.warning("LLM narrative response cited a foreign evidence id; discarding attempt %d.", attempt + 1)
                continue
            inferred = _infer_text_polarity(text)
            if inferred != 0 and inferred != claim.polarity:
                logger.warning("LLM narrative response polarity conflicts with evidence; discarding attempt %d.", attempt + 1)
                continue
            return text, config.NARRATIVE_GENERATOR_LLM
    return render_fallback_text(hotel_name, claim), config.NARRATIVE_GENERATOR_FALLBACK


def build_card(
    profile_id: str, hotel_id: str, hotel_name: str, claims_with_text: list[tuple[Claim, str, str]]
) -> dict[str, Any]:
    """Assembles the on-disk card; `generator` is `"llm"` only if every claim used the LLM."""
    claims_payload = [
        {
            "aspect": claim.aspect, "polarity": claim.polarity, "evidence_ids": claim.evidence_ids,
            "text": text, "generator": generator,
        }
        for claim, text, generator in claims_with_text
    ]
    cited = sorted({eid for claim, _, _ in claims_with_text for eid in claim.evidence_ids})
    generator = (
        config.NARRATIVE_GENERATOR_LLM
        if claims_with_text and all(g == config.NARRATIVE_GENERATOR_LLM for _, _, g in claims_with_text)
        else config.NARRATIVE_GENERATOR_FALLBACK
    )
    return {
        "profile_id": profile_id,
        "hotel_id": hotel_id,
        "hotel_name": hotel_name,
        "claims": claims_payload,
        "text": " ".join(text for _, text, _ in claims_with_text),
        "cited_evidence_ids": cited,
        "generator": generator,
    }


@dataclass
class VerificationResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)


_REQUIRED_CLAIM_KEYS = ("aspect", "polarity", "evidence_ids")


def verify_card(
    card: dict[str, Any], evidence_df: pd.DataFrame, evidence_by_id: Optional[pd.DataFrame] = None
) -> VerificationResult:
    """Re-derives every claim's facts from `evidence_df` and collects every violation found, never trusting the card's self-reported fields; never raises on malformed input."""
    index = evidence_by_id if evidence_by_id is not None else evidence_df.set_index("evidence_id")
    hotel_id = card.get("hotel_id")
    reasons: list[str] = []

    for claim in card.get("claims", []):
        if any(key not in claim for key in _REQUIRED_CLAIM_KEYS) or not claim["evidence_ids"]:
            reasons.append(config.NARRATIVE_REASON_MALFORMED)
            continue
        evidence_ids = claim["evidence_ids"]
        if len(evidence_ids) != len(set(evidence_ids)):
            reasons.append(config.NARRATIVE_REASON_DUPLICATE)

        deduped = list(dict.fromkeys(evidence_ids))
        found_ids = [eid for eid in deduped if eid in index.index]
        if len(found_ids) != len(deduped):
            reasons.append(config.NARRATIVE_REASON_EVIDENCE_NOT_FOUND)

        rows = index.loc[found_ids] if found_ids else index.loc[[]]
        if len(rows) and (rows["hotel_id"] != hotel_id).any():
            reasons.append(config.NARRATIVE_REASON_WRONG_HOTEL)
        if len(rows) and (rows["aspect"] != claim["aspect"]).any():
            reasons.append(config.NARRATIVE_REASON_WRONG_ASPECT)
        if len(rows) and int(rows["polarity"].sum()) * claim["polarity"] < 0:
            reasons.append(config.NARRATIVE_REASON_POLARITY_MISMATCH)

        if claim.get("generator") != config.NARRATIVE_GENERATOR_FALLBACK:
            inferred = _infer_text_polarity(claim.get("text", ""))
            if inferred != 0 and inferred != claim["polarity"]:
                reasons.append(config.NARRATIVE_REASON_TEXT_POLARITY_MISMATCH)

    return VerificationResult(ok=not reasons, reasons=reasons)


def compute_narratives(
    recommendations: list[dict[str, Any]],
    evidence_appendix: dict[str, Any],
    specs: list[PreferenceSpec],
    evidence_df: pd.DataFrame,
    reasoner: Optional[Any],
) -> list[dict[str, Any]]:
    """For every profile's top-5 hotels: compute claims, generate text, assemble and verify the card. Never re-ranks."""
    from prism.decision import _index_evidence

    specs_by_id = {spec.profile_id: spec for spec in specs}
    evidence_index = _index_evidence(evidence_df)
    evidence_by_id = evidence_df.set_index("evidence_id")
    cards: list[dict[str, Any]] = []

    for block in recommendations:
        profile_id = block["profile_id"]
        spec = specs_by_id.get(profile_id)
        if spec is None:
            logger.warning("No parsed profile for %s; skipping its narrative cards.", profile_id)
            continue
        dim_aspects = set(spec.weights) | set(spec.hard_constraints)
        profile_appendix = evidence_appendix.get(profile_id, {}).get("hotels", {})

        for hotel in block["top_hotels"]:
            hotel_appendix = profile_appendix.get(hotel["hotel_id"])
            if hotel_appendix is None:
                logger.warning(
                    "No evidence-appendix entry for %s/%s; narrating from the unrestricted evidence store.",
                    profile_id, hotel["hotel_id"],
                )
                allowed_ids = None
            else:
                allowed_ids = set(hotel_appendix.get("evidence_ids", []))

            claims = compute_narrative_claims(
                evidence_df, hotel["hotel_id"], dim_aspects, allowed_evidence_ids=allowed_ids,
                evidence_index=evidence_index,
            )
            claims_with_text = [
                (claim, *generate_claim_text(reasoner, hotel["hotel_name"], claim)) for claim in claims
            ]
            card = build_card(profile_id, hotel["hotel_id"], hotel["hotel_name"], claims_with_text)
            result = verify_card(card, evidence_df, evidence_by_id=evidence_by_id)
            card["verified"] = result.ok
            if not result.ok:
                logger.error(
                    "Narrative card %s/%s failed verification: %s", profile_id, hotel["hotel_id"], result.reasons,
                )
            cards.append(card)

    return cards


@dataclass
class NarrativeValidationReport:
    n_cards: int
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
            "Narrative validation report",
            f"  cards    : {self.n_cards}",
            f"  errors   : {len(self.errors)}",
            f"  warnings : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


def validate_narratives(
    cards: list[dict[str, Any]], recommendations: Optional[list[dict[str, Any]]] = None
) -> NarrativeValidationReport:
    """Every shipped card must be verified; flags empty cards and, if `recommendations` is given, profiles missing cards entirely."""
    issues: list[ValidationIssue] = []
    n_unverified = sum(1 for card in cards if not card.get("verified"))
    if n_unverified:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "unverified_card", "Card(s) failed citation verification.", n_unverified)
        )
    bad_generators = {card.get("generator") for card in cards} - set(config.VALID_NARRATIVE_GENERATORS)
    if bad_generators:
        issues.append(
            ValidationIssue(
                _SEVERITY_ERROR, "invalid_generator",
                f"generator outside {list(config.VALID_NARRATIVE_GENERATORS)}: {sorted(bad_generators, key=str)}.",
            )
        )
    n_empty = sum(1 for card in cards if not card.get("claims"))
    if n_empty:
        issues.append(
            ValidationIssue(_SEVERITY_WARNING, "empty_card", "Card(s) have zero claims (no evidence at all).", n_empty)
        )
    if recommendations is not None:
        expected = {block["profile_id"] for block in recommendations}
        actual = {card["profile_id"] for card in cards}
        missing = expected - actual
        if missing:
            issues.append(
                ValidationIssue(
                    _SEVERITY_WARNING, "profile_missing_cards",
                    f"No narrative cards at all for profile(s): {sorted(missing)}.", len(missing),
                )
            )
    report = NarrativeValidationReport(n_cards=len(cards), issues=issues)
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


def write_narratives(cards: list[dict[str, Any]], path: Union[str, Path, None] = None) -> Path:
    out = Path(path or config.NARRATIVES_JSON_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(cards, key=lambda c: (c["profile_id"], c["hotel_id"]))
    out.write_text(json.dumps(ordered, indent=2, sort_keys=False) + "\n")
    logger.info("Wrote %d narrative cards to %s", len(ordered), out)
    return out


def load_narratives(path: Union[str, Path, None] = None) -> list[dict[str, Any]]:
    p = Path(path or config.NARRATIVES_JSON_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Narratives not found at {p}. Run scripts/09_narratives.py first.")
    cards: list[dict[str, Any]] = json.loads(p.read_text())
    logger.info("Loaded %d narrative cards from %s", len(cards), p)
    return cards


class NarrativeIntegrityError(RuntimeError):
    """Raised when any card fails citation verification."""

    def __init__(self, report: NarrativeValidationReport) -> None:
        self.report = report
        super().__init__(
            f"Narratives failed {len(report.errors)} integrity check(s): "
            + "; ".join(i.code for i in report.errors)
        )


@dataclass
class NarrativeBuildResult:
    cards: list[dict[str, Any]]
    report: NarrativeValidationReport
    narratives_path: Optional[Path]


_UNSET = object()


def build_narratives(
    recommendations: Optional[list[dict[str, Any]]] = None,
    recommendations_path: Union[str, Path, None] = None,
    evidence_appendix: Optional[dict[str, Any]] = None,
    appendix_path: Union[str, Path, None] = None,
    specs: Optional[list[PreferenceSpec]] = None,
    specs_path: Union[str, Path, None] = None,
    evidence: Optional[pd.DataFrame] = None,
    evidence_path: Union[str, Path, None] = None,
    reasoner: Any = _UNSET,
    out: Union[str, Path, None] = None,
    write: bool = True,
    strict: bool = True,
) -> NarrativeBuildResult:
    """Full narrative-layer build: recommendations + evidence appendix + evidence -> verified narrative cards."""
    config.ensure_directories()

    from prism import evidence as evidence_mod
    from prism import profiles as profiles_mod
    from prism import reasoning as reasoning_mod

    if recommendations is None:
        p = Path(recommendations_path or config.RECOMMENDATIONS_JSON_PATH)
        if not p.exists():
            raise FileNotFoundError(f"Recommendations not found at {p}. Run scripts/08_recommend.py first.")
        recommendations = json.loads(p.read_text())

    if evidence_appendix is None:
        p = Path(appendix_path or config.EVIDENCE_APPENDIX_JSON_PATH)
        if not p.exists():
            raise FileNotFoundError(f"Evidence appendix not found at {p}. Run scripts/08_recommend.py first.")
        evidence_appendix = json.loads(p.read_text())

    specs = specs if specs is not None else profiles_mod.load_profiles_parsed(specs_path)
    evidence_df = evidence if evidence is not None else evidence_mod.load_evidence(evidence_path)
    active_reasoner = reasoning_mod.build_reasoner() if reasoner is _UNSET else reasoner

    cards = compute_narratives(recommendations, evidence_appendix, specs, evidence_df, active_reasoner)
    report = validate_narratives(cards, recommendations)
    if not report.ok and strict:
        raise NarrativeIntegrityError(report)

    written_path: Optional[Path] = None
    if write:
        written_path = write_narratives(cards, out)

    return NarrativeBuildResult(cards=cards, report=report, narratives_path=written_path)
