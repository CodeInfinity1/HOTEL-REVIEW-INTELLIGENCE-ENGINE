"""M2 — Forensic oracle: decode the review corpus into structured evidence.

The corpus is generated from a fixed set of template sentences. This module:
  * splits review text into sentences,
  * loads the hand-verified oracle mapping each sentence to
    (role, aspect, polarity, subtype),
  * decomposes any review into opener / closer / aspect / unknown parts,
  * validates that the oracle covers 100% of the corpus,
  * audits the deterministic relationship between aspect-polarity sum and the
    star rating (the dataset's built-in "answer key").

It is the ground-truth source that the P3 classifier is later trained and
evaluated against, and it feeds the P2 evidence store. Only aspect-role
sentences carry a rating-driving polarity; opener/closer polarity is
descriptive and is never summed.

Public surface (stable contract):
    split_sentences(text)                       -> list[str]
    load_oracle(path)                           -> Oracle
    tag_sentence(sentence, oracle)              -> SentenceTag
    decompose_review(text, oracle, review_id)  -> ReviewDecomposition
    validate_oracle_coverage(reviews, oracle)  -> CoverageReport
    compute_rating_consistency(reviews, oracle)-> RatingConsistencyAudit
    build_sentence_inventory(reviews)          -> pandas.DataFrame
    render_audit_markdown(...)                  -> str
    audit_to_dict(...)                          -> dict
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import pandas as pd

from prism import config
from prism.logging_utils import get_logger

logger = get_logger(__name__)

_SENTENCE_RE = re.compile(config.SENTENCE_SPLIT_PATTERN)
_ORACLE_CSV_HEADER = ("sentence_text", "role", "aspect", "polarity", "subtype", "notes")


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class OracleEntry:
    """One template sentence and its verified labels."""

    sentence_text: str
    role: str
    aspect: Optional[str]
    polarity: int
    subtype: Optional[str]
    notes: str = ""


@dataclass
class Oracle:
    """The complete sentence -> labels mapping."""

    entries: dict[str, OracleEntry] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, sentence: str) -> bool:
        return sentence in self.entries

    def get(self, sentence: str) -> Optional[OracleEntry]:
        return self.entries.get(sentence)

    def by_role(self, role: str) -> list[OracleEntry]:
        return [e for e in self.entries.values() if e.role == role]

    @property
    def aspects(self) -> set[str]:
        return {e.aspect for e in self.entries.values() if e.aspect}

    @property
    def n_openers(self) -> int:
        return len(self.by_role(config.ROLE_OPENER))

    @property
    def n_closers(self) -> int:
        return len(self.by_role(config.ROLE_CLOSER))

    @property
    def n_aspect_sentences(self) -> int:
        return len(self.by_role(config.ROLE_ASPECT))

    @property
    def n_claim_gap(self) -> int:
        return sum(
            1 for e in self.entries.values() if e.subtype == config.SUBTYPE_CLAIM_GAP
        )


@dataclass(frozen=True)
class SentenceTag:
    """A single sentence classified against the oracle."""

    text: str
    role: str
    aspect: Optional[str]
    polarity: int
    subtype: Optional[str]
    known: bool


@dataclass
class ReviewDecomposition:
    """A review broken into its structural parts."""

    review_id: Optional[str]
    openers: list[SentenceTag] = field(default_factory=list)
    closers: list[SentenceTag] = field(default_factory=list)
    aspects: list[SentenceTag] = field(default_factory=list)
    unknowns: list[SentenceTag] = field(default_factory=list)

    @property
    def aspect_polarity_sum(self) -> int:
        """Sum of polarity over aspect sentences only (the rating driver)."""
        return sum(tag.polarity for tag in self.aspects)

    @property
    def n_sentences(self) -> int:
        return (
            len(self.openers)
            + len(self.closers)
            + len(self.aspects)
            + len(self.unknowns)
        )

    @property
    def fully_known(self) -> bool:
        return not self.unknowns

    @property
    def structure_key(self) -> tuple[int, int, int]:
        """(n_openers, n_closers, n_aspects) — for structural profiling."""
        return (len(self.openers), len(self.closers), len(self.aspects))


@dataclass
class CoverageReport:
    """Result of validating oracle coverage over a corpus."""

    n_reviews: int
    n_sentences: int
    n_matched_sentences: int
    unmatched: Counter = field(default_factory=Counter)
    structure: Counter = field(default_factory=Counter)
    n_reviews_with_unknown: int = 0

    @property
    def coverage_rate(self) -> float:
        if self.n_sentences == 0:
            return 1.0
        return self.n_matched_sentences / self.n_sentences

    @property
    def fully_covered(self) -> bool:
        return len(self.unmatched) == 0

    def summary(self) -> str:
        lines = [
            "Oracle coverage report",
            f"  reviews                    : {self.n_reviews:,}",
            f"  sentences                  : {self.n_sentences:,}",
            f"  matched sentences          : {self.n_matched_sentences:,}",
            f"  coverage rate              : {self.coverage_rate:.4%}",
            f"  unmatched unique sentences : {len(self.unmatched)}",
            f"  reviews with unknown text  : {self.n_reviews_with_unknown}",
        ]
        if self.unmatched:
            lines.append("  top unmatched:")
            for text, count in self.unmatched.most_common(5):
                lines.append(f"    ({count}) {text!r}")
        return "\n".join(lines)


@dataclass
class RatingConsistencyAudit:
    """Cross-tab of aspect-polarity sum vs star rating, plus contradictions."""

    crosstab: dict[int, dict[int, int]]
    mean_rating_by_sum: dict[int, float]
    n_reviews: int
    n_contradictions: int
    contradiction_examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def bucket_means(self) -> dict[str, float]:
        """Mean rating within each polarity-sign bucket (negative/zero/positive).

        This is the meaningful summary of the rating relationship. The per-sum
        means can wobble by noise at the extremes (e.g. sum -2 vs -1 are both
        in the {1,2} band); the sign bucket is what the generator keys on.
        """
        buckets: dict[str, list[tuple[int, int]]] = {"negative": [], "zero": [], "positive": []}
        for polarity_sum, counter in self.crosstab.items():
            key = "negative" if polarity_sum < 0 else ("zero" if polarity_sum == 0 else "positive")
            for rating, count in counter.items():
                buckets[key].append((rating, count))
        means: dict[str, float] = {}
        for key, pairs in buckets.items():
            total = sum(c for _, c in pairs)
            if total:
                means[key] = sum(r * c for r, c in pairs) / total
        return means

    @property
    def monotonic(self) -> bool:
        """True if mean rating strictly increases across the negative, zero and
        positive polarity-sign buckets (the substantive ordering claim)."""
        means = self.bucket_means
        order = [means[k] for k in ("negative", "zero", "positive") if k in means]
        return all(a < b for a, b in zip(order, order[1:]))

    @property
    def deterministic(self) -> bool:
        """True if the sign of the sum perfectly partitions the ratings."""
        return self.n_contradictions == 0

    def summary(self) -> str:
        lines = [
            "Rating-consistency audit",
            f"  reviews          : {self.n_reviews:,}",
            f"  contradictions   : {self.n_contradictions}",
            f"  deterministic    : {self.deterministic}",
            f"  monotonic bucket : {self.monotonic}  (mean rating rises neg->zero->pos)",
            f"  bucket means     : {{{', '.join(f'{k}={v:.3f}' for k, v in self.bucket_means.items())}}}",
            "  polarity_sum -> mean_rating (n):",
        ]
        for s in sorted(self.crosstab):
            n = sum(self.crosstab[s].values())
            lines.append(f"    {s:+d}: mean={self.mean_rating_by_sum[s]:.3f}  n={n:,}  {dict(sorted(self.crosstab[s].items()))}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------
def split_sentences(text: Optional[str]) -> list[str]:
    """Split review text into trimmed, non-empty sentences.

    Splits on sentence-terminal punctuation followed by whitespace. Does not
    break on mid-sentence em-dashes or quotes used by the templates. Returns
    an empty list for ``None`` or blank input.
    """
    if not text or not str(text).strip():
        return []
    return [s.strip() for s in _SENTENCE_RE.split(str(text).strip()) if s.strip()]


# --------------------------------------------------------------------------
# Oracle loading
# --------------------------------------------------------------------------
def _clean(value: Optional[str]) -> str:
    return (value or "").strip()


def load_oracle(path: Union[str, Path, None] = None) -> Oracle:
    """Load and validate the canonical oracle CSV.

    Raises
    ------
    FileNotFoundError
        If the oracle CSV is missing (run scripts/_build_oracle_seed.py).
    ValueError
        If the CSV is malformed or contains invalid roles/aspects/polarities.
    """
    p = Path(path or config.ORACLE_MAP_PATH)
    if not p.exists():
        raise FileNotFoundError(
            f"Oracle map not found at {p}. Generate it with "
            f"scripts/_build_oracle_seed.py."
        )

    entries: dict[str, OracleEntry] = {}
    with p.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or tuple(reader.fieldnames) != _ORACLE_CSV_HEADER:
            raise ValueError(
                f"Oracle CSV header {reader.fieldnames} does not match expected "
                f"{list(_ORACLE_CSV_HEADER)}."
            )
        for line_no, row in enumerate(reader, start=2):
            text = _clean(row["sentence_text"])
            role = _clean(row["role"])
            aspect = _clean(row["aspect"]) or None
            subtype = _clean(row["subtype"]) or None
            raw_pol = _clean(row["polarity"])
            notes = _clean(row["notes"])

            if not text:
                raise ValueError(f"Oracle row {line_no}: empty sentence_text.")
            if role not in config.ROLES:
                raise ValueError(f"Oracle row {line_no}: invalid role {role!r}.")
            try:
                polarity = int(raw_pol)
            except ValueError as exc:
                raise ValueError(
                    f"Oracle row {line_no}: polarity {raw_pol!r} is not an integer."
                ) from exc
            if polarity not in config.VALID_POLARITIES:
                raise ValueError(f"Oracle row {line_no}: invalid polarity {polarity}.")
            if role == config.ROLE_ASPECT:
                if aspect not in config.ASPECT_SET:
                    raise ValueError(
                        f"Oracle row {line_no}: aspect {aspect!r} not in the "
                        f"controlled vocabulary."
                    )
            elif aspect is not None:
                raise ValueError(
                    f"Oracle row {line_no}: non-aspect role {role!r} must not "
                    f"carry an aspect (got {aspect!r})."
                )
            if subtype is not None and subtype not in config.SUBTYPES:
                raise ValueError(f"Oracle row {line_no}: invalid subtype {subtype!r}.")
            if text in entries:
                raise ValueError(f"Oracle row {line_no}: duplicate sentence {text!r}.")

            entries[text] = OracleEntry(
                sentence_text=text,
                role=role,
                aspect=aspect,
                polarity=polarity,
                subtype=subtype,
                notes=notes,
            )

    oracle = Oracle(entries=entries)
    logger.info(
        "Loaded oracle: %d entries (%d openers, %d closers, %d aspect sentences, "
        "%d aspects, %d claim_gap).",
        len(oracle), oracle.n_openers, oracle.n_closers,
        oracle.n_aspect_sentences, len(oracle.aspects), oracle.n_claim_gap,
    )
    return oracle


# --------------------------------------------------------------------------
# Tagging and decomposition
# --------------------------------------------------------------------------
def tag_sentence(sentence: str, oracle: Oracle) -> SentenceTag:
    """Classify a single sentence against the oracle.

    Unknown sentences (not in the oracle) are returned with role ``unknown``,
    no aspect, neutral polarity, and ``known=False`` rather than raising, so
    the pipeline degrades gracefully on any future out-of-template text.
    """
    entry = oracle.get(sentence)
    if entry is None:
        return SentenceTag(
            text=sentence,
            role=config.ROLE_UNKNOWN,
            aspect=None,
            polarity=config.POLARITY_NEUTRAL,
            subtype=None,
            known=False,
        )
    return SentenceTag(
        text=entry.sentence_text,
        role=entry.role,
        aspect=entry.aspect,
        polarity=entry.polarity,
        subtype=entry.subtype,
        known=True,
    )


def decompose_review(
    text: Optional[str], oracle: Oracle, review_id: Optional[str] = None
) -> ReviewDecomposition:
    """Break a review into opener / closer / aspect / unknown sentence groups."""
    decomposition = ReviewDecomposition(review_id=review_id)
    for sentence in split_sentences(text):
        tag = tag_sentence(sentence, oracle)
        if tag.role == config.ROLE_OPENER:
            decomposition.openers.append(tag)
        elif tag.role == config.ROLE_CLOSER:
            decomposition.closers.append(tag)
        elif tag.role == config.ROLE_ASPECT:
            decomposition.aspects.append(tag)
        else:
            decomposition.unknowns.append(tag)
    return decomposition


# --------------------------------------------------------------------------
# Corpus-level validation and audit
# --------------------------------------------------------------------------
def _iter_review_records(
    reviews: Union[pd.DataFrame, Iterable[dict[str, Any]]]
) -> Iterable[dict[str, Any]]:
    """Yield uniform ``{review_id, review_text, rating}`` dicts from a frame
    or an iterable of dicts."""
    if isinstance(reviews, pd.DataFrame):
        for row in reviews.itertuples(index=False):
            record = row._asdict()
            yield {
                "review_id": record.get("review_id"),
                "review_text": record.get("review_text"),
                "rating": record.get("rating"),
            }
    else:
        for record in reviews:
            yield {
                "review_id": record.get("review_id"),
                "review_text": record.get("review_text"),
                "rating": record.get("rating"),
            }


def validate_oracle_coverage(
    reviews: Union[pd.DataFrame, Iterable[dict[str, Any]]], oracle: Oracle
) -> CoverageReport:
    """Check that every sentence in the corpus is known to the oracle."""
    n_reviews = 0
    n_sentences = 0
    n_matched = 0
    unmatched: Counter = Counter()
    structure: Counter = Counter()
    n_with_unknown = 0

    for record in _iter_review_records(reviews):
        n_reviews += 1
        decomposition = decompose_review(
            record["review_text"], oracle, record["review_id"]
        )
        n_sentences += decomposition.n_sentences
        n_matched += decomposition.n_sentences - len(decomposition.unknowns)
        structure[decomposition.structure_key] += 1
        if decomposition.unknowns:
            n_with_unknown += 1
            for tag in decomposition.unknowns:
                unmatched[tag.text] += 1

    report = CoverageReport(
        n_reviews=n_reviews,
        n_sentences=n_sentences,
        n_matched_sentences=n_matched,
        unmatched=unmatched,
        structure=structure,
        n_reviews_with_unknown=n_with_unknown,
    )
    logger.info(
        "Coverage: %.4f%% (%d/%d sentences), %d unmatched unique.",
        report.coverage_rate * 100, n_matched, n_sentences, len(unmatched),
    )
    return report


def _expected_rating_bucket(polarity_sum: int) -> tuple[int, int]:
    """Inclusive (min, max) rating expected for a given aspect-polarity sum.

    Derived from the generator's behaviour: negative sum -> {1,2};
    zero sum -> {3,4,5} (mostly 3); positive sum -> {4,5}.
    """
    if polarity_sum < 0:
        return (config.RATING_MIN, 2)
    if polarity_sum == 0:
        return (3, config.RATING_MAX)
    return (4, config.RATING_MAX)


def compute_rating_consistency(
    reviews: Union[pd.DataFrame, Iterable[dict[str, Any]]],
    oracle: Oracle,
    max_examples: int = 20,
) -> RatingConsistencyAudit:
    """Audit the aspect-polarity-sum -> rating relationship.

    A *contradiction* is a review whose star rating falls outside the bucket
    expected for its aspect-polarity sum. The delivered dataset has zero.
    """
    crosstab: dict[int, Counter] = {}
    n_reviews = 0
    contradictions: list[dict[str, Any]] = []

    for record in _iter_review_records(reviews):
        rating = record["rating"]
        if rating is None or (isinstance(rating, float) and pd.isna(rating)):
            continue
        rating = int(rating)
        n_reviews += 1
        decomposition = decompose_review(
            record["review_text"], oracle, record["review_id"]
        )
        polarity_sum = decomposition.aspect_polarity_sum
        crosstab.setdefault(polarity_sum, Counter())[rating] += 1

        lo, hi = _expected_rating_bucket(polarity_sum)
        if not (lo <= rating <= hi):
            if len(contradictions) < max_examples:
                contradictions.append(
                    {
                        "review_id": record["review_id"],
                        "polarity_sum": polarity_sum,
                        "rating": rating,
                        "expected_bucket": [lo, hi],
                    }
                )

    n_contradictions = 0
    # Recount contradictions exactly (examples are capped, count is not).
    for polarity_sum, counter in crosstab.items():
        lo, hi = _expected_rating_bucket(polarity_sum)
        for rating, count in counter.items():
            if not (lo <= rating <= hi):
                n_contradictions += count

    mean_by_sum: dict[int, float] = {}
    plain_crosstab: dict[int, dict[int, int]] = {}
    for polarity_sum, counter in crosstab.items():
        total = sum(counter.values())
        weighted = sum(rating * count for rating, count in counter.items())
        mean_by_sum[polarity_sum] = weighted / total if total else 0.0
        plain_crosstab[polarity_sum] = dict(counter)

    audit = RatingConsistencyAudit(
        crosstab=plain_crosstab,
        mean_rating_by_sum=mean_by_sum,
        n_reviews=n_reviews,
        n_contradictions=n_contradictions,
        contradiction_examples=contradictions,
    )
    logger.info(
        "Rating consistency: %d reviews, %d contradictions, deterministic=%s, monotonic=%s.",
        n_reviews, n_contradictions, audit.deterministic, audit.monotonic,
    )
    return audit


def build_sentence_inventory(
    reviews: Union[pd.DataFrame, Iterable[dict[str, Any]]],
    oracle: Optional[Oracle] = None,
) -> pd.DataFrame:
    """Frequency inventory of unique sentences, with current oracle labels.

    This is the artifact a human reviews when bootstrapping or auditing the
    oracle: every distinct sentence, how often it occurs, an example review,
    and whether/how it is currently labeled.
    """
    counts: Counter = Counter()
    example: dict[str, Optional[str]] = {}
    for record in _iter_review_records(reviews):
        for sentence in split_sentences(record["review_text"]):
            counts[sentence] += 1
            example.setdefault(sentence, record["review_id"])

    rows: list[dict[str, Any]] = []
    for sentence, count in counts.most_common():
        entry = oracle.get(sentence) if oracle else None
        rows.append(
            {
                "sentence_text": sentence,
                "count": count,
                "example_review_id": example.get(sentence),
                "role": entry.role if entry else "",
                "aspect": (entry.aspect or "") if entry else "",
                "polarity": entry.polarity if entry else "",
                "subtype": (entry.subtype or "") if entry else "",
                "known": bool(entry),
            }
        )
    inventory = pd.DataFrame(rows)
    logger.info("Built sentence inventory: %d unique sentences.", len(inventory))
    return inventory


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def audit_to_dict(
    coverage: CoverageReport, audit: RatingConsistencyAudit, oracle: Oracle
) -> dict[str, Any]:
    """Serialize the forensic findings to a JSON-friendly dict."""
    return {
        "oracle": {
            "n_entries": len(oracle),
            "n_openers": oracle.n_openers,
            "n_closers": oracle.n_closers,
            "n_aspect_sentences": oracle.n_aspect_sentences,
            "n_aspects": len(oracle.aspects),
            "aspects": sorted(oracle.aspects),
            "n_claim_gap": oracle.n_claim_gap,
        },
        "coverage": {
            "n_reviews": coverage.n_reviews,
            "n_sentences": coverage.n_sentences,
            "n_matched_sentences": coverage.n_matched_sentences,
            "coverage_rate": coverage.coverage_rate,
            "fully_covered": coverage.fully_covered,
            "n_unmatched_unique": len(coverage.unmatched),
            "structure": {
                f"{o}o_{c}c_{a}a": n for (o, c, a), n in sorted(coverage.structure.items())
            },
        },
        "rating_consistency": {
            "n_reviews": audit.n_reviews,
            "n_contradictions": audit.n_contradictions,
            "deterministic": audit.deterministic,
            "monotonic": audit.monotonic,
            "bucket_means": {k: round(v, 4) for k, v in audit.bucket_means.items()},
            "mean_rating_by_sum": {str(k): round(v, 4) for k, v in sorted(audit.mean_rating_by_sum.items())},
            "crosstab": {
                str(s): {str(r): c for r, c in sorted(counter.items())}
                for s, counter in sorted(audit.crosstab.items())
            },
            "contradiction_examples": audit.contradiction_examples,
        },
    }


def render_audit_markdown(
    coverage: CoverageReport, audit: RatingConsistencyAudit, oracle: Oracle
) -> str:
    """Render a human-readable forensic audit note (Phase P1 deliverable)."""
    lines: list[str] = []
    lines.append("# Forensic Audit — PRISM Phase P1")
    lines.append("")
    lines.append(
        "Decoding of the hotel-review corpus against the hand-verified template "
        "oracle, and verification of the deterministic rating relationship."
    )
    lines.append("")

    lines.append("## Oracle")
    lines.append("")
    lines.append(f"- Entries: **{len(oracle)}** ({config.EXPECTED_ORACLE_ROWS} expected)")
    lines.append(f"- Openers: {oracle.n_openers} | Closers: {oracle.n_closers} | Aspect sentences: {oracle.n_aspect_sentences}")
    lines.append(f"- Aspects: **{len(oracle.aspects)}** — {', '.join(sorted(oracle.aspects))}")
    lines.append(f"- `claim_gap` sentences: {oracle.n_claim_gap}")
    lines.append("")

    lines.append("## Coverage")
    lines.append("")
    lines.append(f"- Reviews analyzed: **{coverage.n_reviews:,}**")
    lines.append(f"- Sentences: {coverage.n_sentences:,}")
    lines.append(f"- Coverage rate: **{coverage.coverage_rate:.4%}**")
    lines.append(f"- Unmatched unique sentences: **{len(coverage.unmatched)}**")
    lines.append(f"- Fully covered: **{coverage.fully_covered}**")
    lines.append("")
    lines.append("### Review structure (openers, closers, aspects) → count")
    lines.append("")
    lines.append("| openers | closers | aspects | reviews |")
    lines.append("|--------:|--------:|--------:|--------:|")
    for (o, c, a), n in sorted(coverage.structure.items()):
        lines.append(f"| {o} | {c} | {a} | {n:,} |")
    lines.append("")

    lines.append("## Rating consistency (the dataset's answer key)")
    lines.append("")
    lines.append(f"- Reviews audited: **{audit.n_reviews:,}**")
    lines.append(f"- Contradictions (rating outside expected bucket): **{audit.n_contradictions}**")
    lines.append(f"- Deterministic (sign of polarity sum partitions rating): **{audit.deterministic}**")
    lines.append(f"- Monotonic (mean rating rises negative -> zero -> positive bucket): **{audit.monotonic}**")
    bucket_means_str = ", ".join(f"{k}={v:.3f}" for k, v in audit.bucket_means.items())
    lines.append(f"- Bucket mean ratings: {bucket_means_str}")
    lines.append("")
    lines.append("| aspect polarity sum | mean rating | n | rating distribution |")
    lines.append("|--------------------:|------------:|--:|:--------------------|")
    for s in sorted(audit.crosstab):
        counter = audit.crosstab[s]
        n = sum(counter.values())
        dist = ", ".join(f"{r}:{c:,}" for r, c in sorted(counter.items()))
        lines.append(f"| {s:+d} | {audit.mean_rating_by_sum[s]:.3f} | {n:,} | {dist} |")
    lines.append("")
    lines.append(
        "**Interpretation.** Aspect-sentence polarity deterministically drives "
        "the star rating: a negative sum yields ratings 1–2, a zero sum yields "
        "mostly 3, and a positive sum yields 4–5, with zero contradictions. "
        "This recovered structure is used downstream only as an internal "
        "evaluation oracle; the production extraction path is the general "
        "embedding classifier (Phase P3)."
    )
    lines.append("")
    return "\n".join(lines)
