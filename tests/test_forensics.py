"""Unit + integration tests for prism.forensics (M2)."""
from __future__ import annotations

import pytest

from prism import config, forensics


# --------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------
def test_split_does_not_break_on_em_dash():
    text = "Pure luxury from check-in to checkout — utterly indulgent."
    assert forensics.split_sentences(text) == [text]


def test_split_multiple_sentences():
    text = "Booked this for a short trip. Overall a solid choice."
    assert forensics.split_sentences(text) == [
        "Booked this for a short trip.",
        "Overall a solid choice.",
    ]


def test_split_handles_none_and_blank():
    assert forensics.split_sentences(None) == []
    assert forensics.split_sentences("   ") == []


# --------------------------------------------------------------------------
# Oracle loading
# --------------------------------------------------------------------------
def test_oracle_shape(oracle):
    assert len(oracle) == config.EXPECTED_ORACLE_ROWS  # 87
    assert oracle.n_openers == 6
    assert oracle.n_closers == 6
    assert oracle.n_aspect_sentences == 75
    assert oracle.n_claim_gap == 3
    assert oracle.aspects == set(config.ASPECTS)


def test_oracle_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        forensics.load_oracle(tmp_path / "no_oracle.csv")


def test_oracle_aspect_entries_have_valid_polarity(oracle):
    for entry in oracle.by_role(config.ROLE_ASPECT):
        assert entry.aspect in config.ASPECT_SET
        assert entry.polarity in (config.POLARITY_POSITIVE, config.POLARITY_NEGATIVE)


# --------------------------------------------------------------------------
# Tagging
# --------------------------------------------------------------------------
def test_tag_known_aspect(oracle):
    tag = forensics.tag_sentence(
        "Spotlessly clean room and an immaculate bathroom.", oracle
    )
    assert tag.known
    assert tag.role == config.ROLE_ASPECT
    assert tag.aspect == "cleanliness"
    assert tag.polarity == config.POLARITY_POSITIVE


def test_tag_unknown_sentence_is_graceful(oracle):
    tag = forensics.tag_sentence("A brand new sentence never seen before.", oracle)
    assert not tag.known
    assert tag.role == config.ROLE_UNKNOWN
    assert tag.aspect is None
    assert tag.polarity == config.POLARITY_NEUTRAL


def test_tag_claim_gap_subtype(oracle):
    tag = forensics.tag_sentence(
        "The beach was a 20-minute drive away, not 'on the beach' as advertised.",
        oracle,
    )
    assert tag.aspect == "beach"
    assert tag.polarity == config.POLARITY_NEGATIVE
    assert tag.subtype == config.SUBTYPE_CLAIM_GAP


# --------------------------------------------------------------------------
# Decomposition
# --------------------------------------------------------------------------
def test_decompose_structure_and_sum(oracle):
    text = (
        "Booked this for a short trip. "
        "Spotlessly clean room and an immaculate bathroom. "
        "WiFi kept dropping during calls, which was frustrating for work. "
        "Overall a solid choice."
    )
    d = forensics.decompose_review(text, oracle, review_id="R1")
    assert d.structure_key == (1, 1, 2)  # 1 opener, 1 closer, 2 aspects
    assert d.fully_known
    aspects = {t.aspect: t.polarity for t in d.aspects}
    assert aspects == {"cleanliness": 1, "wifi_work": -1}
    # Closer/opener polarity is NOT summed; only aspects count.
    assert d.aspect_polarity_sum == 0


def test_decompose_ignores_closer_polarity_in_sum(oracle):
    # A positive closer must not push the aspect sum positive.
    text = (
        "Front desk was rude and unhelpful whenever we asked for anything. "
        "Would book again without hesitation."
    )
    d = forensics.decompose_review(text, oracle)
    assert d.aspect_polarity_sum == -1
    assert len(d.closers) == 1


def test_decompose_unknown_sentence_tracked(oracle):
    text = "Overall a solid choice. This sentence is not in any template."
    d = forensics.decompose_review(text, oracle)
    assert not d.fully_known
    assert len(d.unknowns) == 1


# --------------------------------------------------------------------------
# Expected rating buckets
# --------------------------------------------------------------------------
def test_expected_rating_bucket():
    assert forensics._expected_rating_bucket(-2) == (config.RATING_MIN, 2)
    assert forensics._expected_rating_bucket(-1) == (config.RATING_MIN, 2)
    assert forensics._expected_rating_bucket(0) == (3, config.RATING_MAX)
    assert forensics._expected_rating_bucket(1) == (4, config.RATING_MAX)
    assert forensics._expected_rating_bucket(3) == (4, config.RATING_MAX)


# --------------------------------------------------------------------------
# Coverage + audit on the sample corpus
# --------------------------------------------------------------------------
def test_coverage_full_on_sample(oracle, sample_raw_reviews):
    report = forensics.validate_oracle_coverage(sample_raw_reviews, oracle)
    assert report.fully_covered
    assert report.coverage_rate == 1.0
    assert report.n_reviews == 4


def test_coverage_flags_novel_sentence(oracle, sample_raw_reviews):
    reviews = sample_raw_reviews + [
        {
            "review_id": "T999",
            "review_text": "This is a totally novel sentence not in the oracle.",
            "rating": 3,
        }
    ]
    report = forensics.validate_oracle_coverage(reviews, oracle)
    assert not report.fully_covered
    assert len(report.unmatched) == 1


def test_audit_consistent_sample(oracle, sample_raw_reviews):
    audit = forensics.compute_rating_consistency(sample_raw_reviews, oracle)
    assert audit.n_contradictions == 0
    assert audit.deterministic


def test_audit_detects_injected_contradiction(oracle):
    # All-positive aspects but a 1-star rating -> must be flagged.
    reviews = [
        {
            "review_id": "BAD1",
            "review_text": "Spotlessly clean room and an immaculate bathroom.",
            "rating": 1,
        }
    ]
    audit = forensics.compute_rating_consistency(reviews, oracle)
    assert audit.n_contradictions == 1
    assert not audit.deterministic


def test_audit_skips_pandas_na_rating(oracle):
    # Nullable Int64 columns surface missing ratings as pandas.NA, not float NaN.
    # The null guard must skip these rows instead of crashing on int(pd.NA).
    import pandas as pd

    reviews = pd.DataFrame(
        {
            "review_id": ["R1", "R2"],
            "review_text": [
                "Spotlessly clean room and an immaculate bathroom.",
                "Spotlessly clean room and an immaculate bathroom.",
            ],
            "rating": pd.array([5, pd.NA], dtype="Int64"),
        }
    )
    audit = forensics.compute_rating_consistency(reviews, oracle)
    assert audit.n_reviews == 1
    assert audit.n_contradictions == 0


def test_sentence_inventory(oracle, sample_raw_reviews):
    inv = forensics.build_sentence_inventory(sample_raw_reviews, oracle)
    assert set(
        ["sentence_text", "count", "example_review_id", "role", "aspect", "known"]
    ).issubset(inv.columns)
    assert inv["known"].all()  # every sample sentence is a known template


# --------------------------------------------------------------------------
# Integration against the real corpus (skips if raw data absent)
# --------------------------------------------------------------------------
def test_real_corpus_full_coverage(oracle, real_reviews_df):
    report = forensics.validate_oracle_coverage(real_reviews_df, oracle)
    assert report.fully_covered, f"unmatched: {list(report.unmatched)[:5]}"
    assert report.coverage_rate == 1.0
    assert report.n_reviews == config.EXPECTED_N_REVIEWS


def test_real_corpus_deterministic_rating(oracle, real_reviews_df):
    audit = forensics.compute_rating_consistency(real_reviews_df, oracle)
    assert audit.n_contradictions == 0
    assert audit.deterministic
    assert audit.monotonic  # bucket means rise negative -> zero -> positive
    assert audit.bucket_means["negative"] < audit.bucket_means["zero"]
    assert audit.bucket_means["zero"] < audit.bucket_means["positive"]
