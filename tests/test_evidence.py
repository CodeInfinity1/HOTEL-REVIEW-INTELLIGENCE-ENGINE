"""Unit + integration tests for prism.evidence (M3, Phase P2).

Covers the backend contract, evidence extraction, stable id generation, schema
validation, referential integrity, distribution invariants, golden facts on the
hand-built sample corpus, the parquet round-trip, the build orchestrator, and
the stage-03 CLI. Integration tests against the full corpus skip when the raw
data is absent.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from prism import config, data_io, evidence, forensics


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture
def sample_reviews_df(sample_raw_reviews) -> pd.DataFrame:
    return data_io.normalize_reviews(sample_raw_reviews)


@pytest.fixture
def oracle_backend(oracle) -> evidence.OracleBackend:
    return evidence.OracleBackend(oracle)


@pytest.fixture
def sample_evidence(sample_reviews_df, oracle_backend) -> pd.DataFrame:
    return evidence.extract_evidence(sample_reviews_df, oracle_backend)


# Golden facts planted in the sample corpus (conftest.sample_raw_reviews).
# Keyed by (review_id, sentence_idx) -> (aspect, polarity, subtype). sentence_idx
# is the 0-based position within the *full* review, so openers/closers count.
SAMPLE_GOLDEN: dict[tuple[str, int], tuple[str, int, object]] = {
    ("T001", 1): ("cleanliness", 1, None),
    ("T001", 2): ("service_staff", 1, None),
    ("T002", 1): ("wifi_work", -1, None),
    ("T002", 2): ("service_staff", -1, None),
    ("T003", 0): ("cleanliness", 1, None),
    ("T003", 1): ("quiet", -1, None),
    ("T004", 0): ("luxury", 1, None),
    ("T004", 1): ("beach", -1, "claim_gap"),
}

# Ground-truth distribution of the delivered 50,000-review corpus (measured from
# the committed reviews + oracle; these are the P2 exit-criteria numbers).
REAL_EVIDENCE_ROWS = 91_439
REAL_ASPECT_PER_REVIEW = {1: 12_969, 2: 32_623, 3: 4_408}
REAL_PER_ASPECT = {
    "cleanliness": 6_535, "service_staff": 6_745, "luxury": 6_458,
    "wifi_work": 7_071, "spa": 6_769, "nightlife": 7_141, "culture": 6_676,
    "location": 5_419, "safety": 4_267, "quiet": 5_437, "family": 5_413,
    "food": 5_215, "value": 7_105, "accessibility": 5_927, "beach": 5_261,
}
REAL_CLAIM_GAP = 1_955
REAL_POLARITY = {1: 58_557, -1: 32_882}


@pytest.fixture(scope="session")
def real_evidence(real_reviews_df, oracle) -> pd.DataFrame:
    """Evidence built from the full corpus (skips if raw data absent)."""
    return evidence.extract_evidence(real_reviews_df, evidence.OracleBackend(oracle))


def _load_stage03():
    """Import scripts/03_extract.py (name starts with a digit -> load by path)."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "03_extract.py"
    spec = importlib.util.spec_from_file_location("stage03", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Backend contract
# --------------------------------------------------------------------------
def test_backend_label_is_frozen():
    label = evidence.BackendLabel(role="aspect", aspect="beach", polarity=-1, confidence=1.0)
    assert label.subtype is None
    with pytest.raises(Exception):
        label.polarity = 1  # type: ignore[misc]


def test_oracle_backend_classify_alignment_and_confidence(oracle_backend):
    sentences = [
        "Spotlessly clean room and an immaculate bathroom.",  # aspect +1
        "Booked this for a short trip.",                       # opener
        "A brand new sentence never seen before.",             # unknown
    ]
    labels = oracle_backend.classify(sentences)
    assert len(labels) == len(sentences)
    assert oracle_backend.name == config.SOURCE_ORACLE
    assert labels[0].role == config.ROLE_ASPECT
    assert labels[0].aspect == "cleanliness"
    assert labels[0].polarity == config.POLARITY_POSITIVE
    assert labels[0].confidence == config.ORACLE_CONFIDENCE
    assert labels[1].role == config.ROLE_OPENER
    assert labels[2].role == config.ROLE_UNKNOWN


def test_make_backend_oracle(oracle):
    backend = evidence.make_backend(config.SOURCE_ORACLE, oracle)
    assert isinstance(backend, evidence.OracleBackend)
    assert backend.name == config.SOURCE_ORACLE


def test_make_backend_model_missing_artifact_raises(monkeypatch, tmp_path):
    # Phase P3: the model backend is now implemented (it was a NotImplementedError
    # stub in P2). Without a trained artifact it raises an actionable FileNotFoundError.
    monkeypatch.setattr(config, "CLASSIFIER_MODEL_PATH", tmp_path / "absent_model.npz")
    with pytest.raises(FileNotFoundError):
        evidence.make_backend(config.SOURCE_MODEL)


def test_make_backend_model_loads_trained_backend(monkeypatch, tmp_path):
    # With a trained artifact present, make_backend('model') returns the swap-in
    # backend that satisfies the same contract as the oracle.
    from prism import classifier

    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=64), min_similarity=0.0
    ).fit(["a spotlessly clean room", "rude and unhelpful staff"],
          ["cleanliness|+1", "service_staff|-1"])
    model_path = tmp_path / "model.npz"
    clf.save(model_path)
    monkeypatch.setattr(config, "CLASSIFIER_MODEL_PATH", model_path)
    monkeypatch.setattr(config, "EMBEDDING_CACHE_DIR", tmp_path / "emb")

    backend = evidence.make_backend(config.SOURCE_MODEL)
    assert backend.name == config.SOURCE_MODEL
    labels = backend.classify(["a spotlessly clean room"])
    assert labels[0].role == config.ROLE_ASPECT
    assert labels[0].aspect == "cleanliness"
    assert labels[0].polarity == config.POLARITY_POSITIVE


def test_make_backend_unknown_raises():
    with pytest.raises(ValueError):
        evidence.make_backend("nonsense")


# --------------------------------------------------------------------------
# Extraction — schema, dtypes, structure
# --------------------------------------------------------------------------
def test_extract_schema_and_dtypes(sample_evidence):
    assert list(sample_evidence.columns) == list(evidence.EVIDENCE_COLUMNS)
    assert str(sample_evidence["evidence_id"].dtype).startswith("string")
    assert str(sample_evidence["sentence_idx"].dtype) == "int64"
    assert str(sample_evidence["polarity"].dtype) == "int64"
    assert isinstance(sample_evidence["aspect"].dtype, pd.CategoricalDtype)
    assert isinstance(sample_evidence["source"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_datetime64_any_dtype(sample_evidence["review_date"])
    assert str(sample_evidence["backend_confidence"].dtype) == "float64"


def test_extract_only_aspect_rows(sample_evidence):
    # Every sample review has exactly 2 aspect sentences -> 8 rows total.
    assert len(sample_evidence) == 8
    assert sample_evidence["aspect"].notna().all()
    assert set(sample_evidence["source"]) == {config.SOURCE_ORACLE}
    assert (sample_evidence["backend_confidence"] == 1.0).all()


def test_extract_evidence_id_format(sample_evidence):
    for row in sample_evidence.itertuples(index=False):
        assert row.evidence_id == f"{row.review_id}{config.EVIDENCE_ID_DELIMITER}{row.sentence_idx}"
    assert sample_evidence["evidence_id"].is_unique


def test_extract_metadata_is_carried_from_review(sample_evidence, sample_reviews_df):
    row = sample_evidence[sample_evidence["review_id"] == "T001"].iloc[0]
    assert row["hotel_id"] == "H999"
    assert row["year_month"] == "2024-06"
    assert bool(row["verified"]) is True
    # T002's traveler_type is null in the source and must stay null (not invented).
    t002 = sample_evidence[sample_evidence["review_id"] == "T002"].iloc[0]
    assert pd.isna(t002["traveler_type"])


def test_extract_missing_review_column_raises(sample_reviews_df, oracle_backend):
    broken = sample_reviews_df.drop(columns=["hotel_id"])
    with pytest.raises(ValueError):
        evidence.extract_evidence(broken, oracle_backend)


def test_extract_is_deterministic(sample_reviews_df, oracle_backend):
    a = evidence.extract_evidence(sample_reviews_df, oracle_backend)
    b = evidence.extract_evidence(sample_reviews_df, oracle_backend)
    pd.testing.assert_frame_equal(a, b)


class _LengthMismatchBackend:
    name = config.SOURCE_ORACLE

    def classify(self, sentences):
        return []  # violates the 1:1 contract


def test_extract_rejects_backend_length_mismatch(sample_reviews_df):
    with pytest.raises(ValueError):
        evidence.extract_evidence(sample_reviews_df, _LengthMismatchBackend())


# --------------------------------------------------------------------------
# Golden facts (planted structure in the sample corpus)
# --------------------------------------------------------------------------
def test_golden_sample_evidence(sample_evidence):
    got = {
        (r.review_id, int(r.sentence_idx)): (r.aspect, int(r.polarity),
                                             None if pd.isna(r.subtype) else r.subtype)
        for r in sample_evidence.itertuples(index=False)
    }
    assert got == SAMPLE_GOLDEN


def test_golden_claim_gap_preserved(sample_evidence):
    beach = sample_evidence[sample_evidence["aspect"] == "beach"].iloc[0]
    assert beach["review_id"] == "T004"
    assert beach["polarity"] == config.POLARITY_NEGATIVE
    assert beach["subtype"] == config.SUBTYPE_CLAIM_GAP


# --------------------------------------------------------------------------
# Validation — clean case
# --------------------------------------------------------------------------
def test_validate_clean_sample_ok(sample_evidence, sample_reviews_df):
    report = evidence.validate_evidence(sample_evidence, sample_reviews_df)
    assert report.ok  # warnings (row-count drift, unused aspects) allowed; errors are not
    assert report.n_rows == 8
    assert report.n_reviews_covered == 4
    assert report.n_reviews_total == 4
    assert report.aspect_per_review_dist == {2: 4}
    assert report.n_claim_gap == 1


def test_validate_without_reviews_skips_referential(sample_evidence):
    report = evidence.validate_evidence(sample_evidence)  # no reviews frame
    assert report.ok
    assert not any(i.code == "orphan_review_reference" for i in report.issues)


# --------------------------------------------------------------------------
# Validation — schema / integrity failures
# --------------------------------------------------------------------------
def test_validate_missing_column(sample_evidence):
    report = evidence.validate_evidence(sample_evidence.drop(columns=["aspect"]))
    assert not report.ok
    assert any(i.code == "missing_columns" for i in report.errors)


def test_validate_duplicate_evidence_id(sample_evidence, sample_reviews_df):
    dupes = pd.concat([sample_evidence, sample_evidence.iloc[[0]]], ignore_index=True)
    report = evidence.validate_evidence(dupes, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "duplicate_evidence_id" for i in report.errors)


def test_validate_missing_aspect(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt["aspect"] = corrupt["aspect"].astype("object")
    corrupt.loc[corrupt.index[0], "aspect"] = None
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "missing_aspect" for i in report.errors)


def test_validate_invalid_aspect(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt["aspect"] = corrupt["aspect"].astype("object")
    corrupt.loc[corrupt.index[0], "aspect"] = "not_a_real_aspect"
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "invalid_aspect" for i in report.errors)


def test_validate_missing_polarity(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt["polarity"] = corrupt["polarity"].astype("Int64")
    corrupt.loc[corrupt.index[0], "polarity"] = pd.NA
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "missing_polarity" for i in report.errors)


def test_validate_invalid_polarity(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt.loc[corrupt.index[0], "polarity"] = 5
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "invalid_polarity" for i in report.errors)


def test_validate_orphan_review_reference(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt["review_id"] = corrupt["review_id"].astype("object")
    corrupt.loc[corrupt.index[0], "review_id"] = "GHOST"
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "orphan_review_reference" for i in report.errors)


def test_validate_hotel_id_mismatch(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt.loc[corrupt.index[0], "hotel_id"] = "H_WRONG"
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "hotel_id_mismatch" for i in report.errors)


def test_validate_invalid_source(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt["source"] = corrupt["source"].astype("object")
    corrupt.loc[corrupt.index[0], "source"] = "bogus"
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "invalid_source" for i in report.errors)


def test_validate_bad_confidence(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt.loc[corrupt.index[0], "backend_confidence"] = 2.0
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "invalid_backend_confidence" for i in report.errors)


# --------------------------------------------------------------------------
# Persistence round-trip
# --------------------------------------------------------------------------
def test_parquet_round_trip(sample_evidence, tmp_path):
    out = tmp_path / "evidence.parquet"
    evidence.write_evidence_parquet(sample_evidence, out)
    assert out.exists()

    reloaded = evidence.load_evidence(out)
    assert list(reloaded.columns) == list(evidence.EVIDENCE_COLUMNS)
    assert len(reloaded) == len(sample_evidence)
    assert reloaded["evidence_id"].tolist() == sample_evidence["evidence_id"].tolist()
    assert pd.api.types.is_datetime64_any_dtype(reloaded["review_date"])


def test_load_evidence_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        evidence.load_evidence(tmp_path / "nope.parquet")


# --------------------------------------------------------------------------
# Build orchestrator
# --------------------------------------------------------------------------
def test_build_evidence_writes_and_reports(sample_reviews_df, oracle_backend, tmp_path):
    out = tmp_path / "evidence.parquet"
    result = evidence.build_evidence(
        oracle_backend, reviews=sample_reviews_df, evidence_out=out, write=True
    )
    assert result.backend == config.SOURCE_ORACLE
    assert result.evidence_path == out
    assert out.exists()
    assert result.report.ok
    assert len(result.evidence) == 8


def test_build_evidence_no_write(sample_reviews_df, oracle_backend, tmp_path):
    out = tmp_path / "evidence.parquet"
    result = evidence.build_evidence(
        oracle_backend, reviews=sample_reviews_df, evidence_out=out, write=False
    )
    assert result.evidence_path is None
    assert not out.exists()
    assert len(result.evidence) == 8


class _BadAspectBackend:
    name = config.SOURCE_ORACLE

    def classify(self, sentences):
        # Label every sentence as an aspect with an out-of-vocabulary aspect.
        return [
            evidence.BackendLabel(role=config.ROLE_ASPECT, aspect="bogus_aspect",
                                  polarity=1, confidence=1.0)
            for _ in sentences
        ]


def test_build_evidence_strict_raises_on_integrity_error(sample_reviews_df, tmp_path):
    out = tmp_path / "evidence.parquet"
    with pytest.raises(evidence.EvidenceIntegrityError) as excinfo:
        evidence.build_evidence(
            _BadAspectBackend(), reviews=sample_reviews_df, evidence_out=out,
            write=True, strict=True,
        )
    assert any(i.code == "invalid_aspect" for i in excinfo.value.report.errors)
    assert not out.exists()  # nothing persisted on a strict failure


def test_build_evidence_non_strict_reports_but_does_not_raise(sample_reviews_df, tmp_path):
    out = tmp_path / "evidence.parquet"
    result = evidence.build_evidence(
        _BadAspectBackend(), reviews=sample_reviews_df, evidence_out=out,
        write=True, strict=False,
    )
    assert not result.report.ok
    assert out.exists()  # persisted for inspection when explicitly allowed


# --------------------------------------------------------------------------
# CLI (stage 03)
# --------------------------------------------------------------------------
def test_cli_success(sample_reviews_df, tmp_path):
    reviews_path = tmp_path / "reviews.parquet"
    data_io.write_reviews_parquet(sample_reviews_df, reviews_path)
    evidence_path = tmp_path / "evidence.parquet"

    stage03 = _load_stage03()
    rc = stage03.main(["--reviews", str(reviews_path), "--evidence-out", str(evidence_path)])
    assert rc == 0
    assert evidence_path.exists()
    reloaded = evidence.load_evidence(evidence_path)
    assert len(reloaded) == 8


def test_cli_no_write(sample_reviews_df, tmp_path):
    reviews_path = tmp_path / "reviews.parquet"
    data_io.write_reviews_parquet(sample_reviews_df, reviews_path)
    evidence_path = tmp_path / "evidence.parquet"

    stage03 = _load_stage03()
    rc = stage03.main([
        "--reviews", str(reviews_path), "--evidence-out", str(evidence_path), "--no-write",
    ])
    assert rc == 0
    assert not evidence_path.exists()


def test_cli_missing_reviews_returns_2(tmp_path):
    stage03 = _load_stage03()
    rc = stage03.main(["--reviews", str(tmp_path / "nope.parquet")])
    assert rc == 2


def test_cli_model_backend_missing_artifact_returns_2(monkeypatch, tmp_path):
    # Phase P3: --backend model is a real path now; with no trained model the CLI
    # reports an input/IO error (exit 2), just like a missing reviews file.
    monkeypatch.setattr(config, "CLASSIFIER_MODEL_PATH", tmp_path / "absent_model.npz")
    stage03 = _load_stage03()
    rc = stage03.main(["--backend", "model"])
    assert rc == 2


# --------------------------------------------------------------------------
# Integration against the real corpus (skips if raw data absent)
# --------------------------------------------------------------------------
def test_real_evidence_row_count(real_evidence):
    assert len(real_evidence) == REAL_EVIDENCE_ROWS


def test_real_aspects_per_review_distribution(real_evidence):
    per_review = real_evidence.groupby("review_id", observed=True).size()
    dist = {int(k): int(v) for k, v in per_review.value_counts().items()}
    assert dist == REAL_ASPECT_PER_REVIEW
    assert sum(dist.values()) == config.EXPECTED_N_REVIEWS  # every review represented


def test_real_per_aspect_totals(real_evidence):
    counts = real_evidence["aspect"].value_counts()
    got = {a: int(counts.get(a, 0)) for a in config.ASPECTS}
    assert got == REAL_PER_ASPECT


def test_real_polarity_and_claim_gap(real_evidence):
    pol = {int(k): int(v) for k, v in real_evidence["polarity"].value_counts().items()}
    assert pol == REAL_POLARITY
    assert int((real_evidence["subtype"] == config.SUBTYPE_CLAIM_GAP).sum()) == REAL_CLAIM_GAP


def test_real_referential_integrity(real_evidence, real_reviews_df):
    report = evidence.validate_evidence(real_evidence, real_reviews_df)
    assert report.ok, f"unexpected errors: {report.errors}"
    assert report.n_reviews_covered == config.EXPECTED_N_REVIEWS
    assert real_evidence["evidence_id"].is_unique
    assert set(real_evidence["review_id"]).issubset(set(real_reviews_df["review_id"]))


# --------------------------------------------------------------------------
# Finding 1 — sentences are classified once per unique text, mapped back
# --------------------------------------------------------------------------
# Sample-corpus evidence order (occurrence order); pins that dedup does not
# reorder or renumber rows.
EXPECTED_SAMPLE_EVIDENCE_ORDER = [
    "T001#1", "T001#2", "T002#1", "T002#2", "T003#0", "T003#1", "T004#0", "T004#1",
]


class _CountingBackend:
    """Wraps a backend and records each batch of sentences it is asked to label."""

    def __init__(self, inner):
        self._inner = inner
        self.name = inner.name
        self.batches: list[list[str]] = []

    def classify(self, sentences):
        self.batches.append(list(sentences))
        return self._inner.classify(sentences)


def test_dedup_classifies_each_unique_sentence_once(sample_reviews_df, oracle_backend):
    # The sample corpus repeats one sentence (T001 and T003): 12 occurrences,
    # 11 unique. The backend must be handed each unique sentence exactly once.
    all_sentences = [
        s for text in sample_reviews_df["review_text"]
        for s in forensics.split_sentences(text)
    ]
    n_total = len(all_sentences)
    n_unique = len(set(all_sentences))
    assert n_unique < n_total  # there is at least one duplicate to collapse

    counting = _CountingBackend(oracle_backend)
    evidence.extract_evidence(sample_reviews_df, counting)

    assert len(counting.batches) == 1               # classify invoked once
    submitted = counting.batches[0]
    assert len(submitted) == n_unique               # only the uniques submitted
    assert len(submitted) == len(set(submitted))    # and each appears once


def test_dedup_labels_match_direct_per_occurrence_classification(sample_evidence, oracle_backend):
    # Each emitted row's label must equal classifying that exact sentence alone,
    # proving the map-back is identical to labeling every occurrence directly.
    for row in sample_evidence.itertuples(index=False):
        label = oracle_backend.classify([row.sentence_text])[0]
        assert label.role == config.ROLE_ASPECT
        assert row.aspect == label.aspect
        assert int(row.polarity) == label.polarity
        assert (None if pd.isna(row.subtype) else row.subtype) == label.subtype


def test_dedup_preserves_evidence_order_and_ids(sample_evidence):
    assert sample_evidence["evidence_id"].tolist() == EXPECTED_SAMPLE_EVIDENCE_ORDER
    assert sample_evidence["evidence_id"].is_unique


# --------------------------------------------------------------------------
# Finding 2 — aspect polarity must be -1 or +1 (never neutral)
# --------------------------------------------------------------------------
def test_validate_rejects_zero_polarity(sample_evidence, sample_reviews_df):
    corrupt = sample_evidence.copy()
    corrupt.loc[corrupt.index[0], "polarity"] = config.POLARITY_NEUTRAL  # 0
    report = evidence.validate_evidence(corrupt, sample_reviews_df)
    assert not report.ok
    assert any(i.code == "invalid_polarity" for i in report.errors)


# --------------------------------------------------------------------------
# Finding 3 — merge keys cast to StringDtype (robust join)
# --------------------------------------------------------------------------
def test_merge_joins_when_review_id_is_object_dtype(sample_reviews_df, oracle_backend):
    # Even if review_id arrives as plain object dtype, the StringDtype cast must
    # keep the metadata join intact (no null/orphan hotel_id).
    reviews = sample_reviews_df.copy()
    reviews["review_id"] = reviews["review_id"].astype("object")
    ev = evidence.extract_evidence(reviews, oracle_backend)
    assert ev["hotel_id"].notna().all()
    assert (ev["hotel_id"] == "H999").all()
    assert ev["year_month"].notna().all()
