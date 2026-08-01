"""Unit + integration tests for prism.classifier (M4, Phase P3).

The classifier is a sentence-embedding backend that must be interchangeable with
the Phase-P2 oracle. These tests pin the pieces that make that true:

  * the embedder abstraction (deterministic, L2-normalized) and the persistent
    embedding cache,
  * the 31-class label encoding,
  * the nearest-centroid head (fit / predict / confidence / non-aspect threshold),
  * model save/load,
  * the ModelBackend satisfying the exact `BackendLabel` contract,
  * the training pipeline (occurrence dataset, stratified split, evaluate),
  * the novel-sentence generalization exhibit,
  * an integration check that model-built evidence matches oracle-built evidence.

All *unit* tests use the dependency-free HashingEmbedder so the suite runs
without torch. Tests that need the real sentence-transformer skip when the
library or its model is unavailable, matching the project's skip-when-absent
convention (see conftest.real_reviews_df).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prism import classifier, config, data_io, evidence


def _load_stage04():
    """Import scripts/04_train_eval.py (name starts with a digit -> load by path)."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "04_train_eval.py"
    spec = importlib.util.spec_from_file_location("stage04", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Helpers / fixtures
# --------------------------------------------------------------------------
class _CountingEmbedder:
    """Wraps an embedder and counts how many sentences it actually encodes."""

    def __init__(self, inner):
        self._inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.n_encoded = 0

    def encode(self, sentences):
        self.n_encoded += len(sentences)
        return self._inner.encode(sentences)


def _toy_training():
    """Three well-separated clusters with duplicates: two aspect classes + non-aspect."""
    texts = [
        "the room was spotless and perfectly clean",
        "an immaculate spotless and very clean room",
        "the front desk staff were rude and unhelpful",
        "rude unhelpful staff at the reception desk",
        "we stayed here for a couple of nights",
        "would definitely choose to come back again",
    ]
    labels = [
        "cleanliness|+1", "cleanliness|+1",
        "service_staff|-1", "service_staff|-1",
        config.NON_ASPECT_CLASS, config.NON_ASPECT_CLASS,
    ]
    return texts, labels


@pytest.fixture
def sample_reviews_df(sample_raw_reviews) -> pd.DataFrame:
    return data_io.normalize_reviews(sample_raw_reviews)


# --------------------------------------------------------------------------
# Label encoding (the 31-class scheme)
# --------------------------------------------------------------------------
def test_class_label_round_trip():
    assert classifier.make_class_label("cleanliness", 1) == "cleanliness|+1"
    assert classifier.make_class_label("wifi_work", -1) == "wifi_work|-1"
    assert classifier.parse_class_label("cleanliness|+1") == ("cleanliness", 1)
    assert classifier.parse_class_label("wifi_work|-1") == ("wifi_work", -1)


def test_non_aspect_label_round_trip():
    assert classifier.make_class_label(None, 0) == config.NON_ASPECT_CLASS
    assert classifier.parse_class_label(config.NON_ASPECT_CLASS) == (None, 0)


def test_class_label_space_is_31():
    # The controlled label space is 15 aspects x 2 polarities + non_aspect = 31.
    labels = {config.NON_ASPECT_CLASS}
    for aspect in config.ASPECTS:
        labels.add(classifier.make_class_label(aspect, 1))
        labels.add(classifier.make_class_label(aspect, -1))
    assert len(labels) == config.N_CLASSES == 31


# --------------------------------------------------------------------------
# HashingEmbedder (deterministic, normalized, torch-free)
# --------------------------------------------------------------------------
def test_hashing_embedder_shape_normalized_deterministic():
    emb = classifier.HashingEmbedder(dim=64)
    vecs = emb.encode(["hello world", "hello world", "a totally different string"])
    assert vecs.shape == (3, 64)
    np.testing.assert_allclose(vecs[0], vecs[1])          # identical text -> identical vector
    assert not np.allclose(vecs[0], vecs[2])              # different text -> different vector
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)     # L2-normalized

    # Deterministic across instances/processes (no salted builtin hash).
    emb2 = classifier.HashingEmbedder(dim=64)
    np.testing.assert_allclose(emb2.encode(["hello world"])[0], vecs[0])


def test_hashing_embedder_empty_string_is_zero_vector():
    emb = classifier.HashingEmbedder(dim=32)
    v = emb.encode(["", "   "])
    assert np.allclose(v, 0.0)  # nothing to hash -> zero vector (routed to non-aspect later)


# --------------------------------------------------------------------------
# Embedding cache (encode once, reuse offline)
# --------------------------------------------------------------------------
def test_cached_embedder_persists_and_reuses(tmp_path):
    v1 = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=32), cache_dir=tmp_path).encode(["alpha", "beta"])

    spy = _CountingEmbedder(classifier.HashingEmbedder(dim=32))
    cached = classifier.CachedEmbedder(spy, cache_dir=tmp_path)
    v2 = cached.encode(["alpha", "beta"])
    np.testing.assert_allclose(v1, v2)
    assert spy.n_encoded == 0                    # both served entirely from disk cache

    assert cached.n_hits == 2 and cached.n_misses == 0   # counters track effectiveness

    cached.encode(["alpha", "gamma"])            # one hit, one miss
    assert spy.n_encoded == 1                    # only the miss was recomputed
    assert cached.n_hits == 3 and cached.n_misses == 1


def test_cached_embedder_counts_unique_encodes(tmp_path):
    # The meaningful cost is *unique* encodes, not per-lookup misses: a batch with
    # duplicate cache-misses must embed each unique sentence once.
    spy = _CountingEmbedder(classifier.HashingEmbedder(dim=16))
    cached = classifier.CachedEmbedder(spy, cache_dir=tmp_path)
    cached.encode(["p", "p", "q", "p"])
    assert spy.n_encoded == 2       # inner embedder saw only the 2 unique sentences
    assert cached.n_encoded == 2    # ... and the effectiveness counter agrees
    assert cached.n_misses == 4     # while per-lookup misses count every occurrence


def test_cached_embedder_invalidates_when_cache_id_changes(tmp_path):
    # Cache identity includes the embedder's cache_id (model identity/version), so a
    # changed model under the SAME name must not silently reuse stale vectors.
    class _Versioned:
        def __init__(self, cache_id):
            self.name = "shared-name"      # deliberately unchanged across versions
            self.cache_id = cache_id
            self.dim = 8
            self._inner = classifier.HashingEmbedder(dim=8)

        def encode(self, sentences):
            return self._inner.encode(sentences)

    classifier.CachedEmbedder(_Versioned("rev-1"), cache_dir=tmp_path).encode(["hello"])

    same = classifier.CachedEmbedder(_Versioned("rev-1"), cache_dir=tmp_path)
    same.encode(["hello"])
    assert same.n_encoded == 0        # identical cache_id -> reused

    changed = classifier.CachedEmbedder(_Versioned("rev-2"), cache_dir=tmp_path)
    changed.encode(["hello"])
    assert changed.n_encoded == 1     # cache_id changed -> stale -> recomputed


def test_cache_id_defaults_to_name_when_absent(tmp_path):
    # Embedders without an explicit cache_id (e.g. the hashing embedder wrapper in
    # tests) fall back to name, so the cache still functions.
    inner = classifier.HashingEmbedder(dim=16)
    c = classifier.CachedEmbedder(inner, cache_dir=tmp_path)
    assert c.cache_id == inner.cache_id  # HashingEmbedder exposes cache_id == name
    c.encode(["x"])
    assert classifier.CachedEmbedder(inner, cache_dir=tmp_path).encode(["x"]) is not None


def test_cached_embedder_keys_by_embedder_name(tmp_path):
    # Different embedders must not read each other's cached vectors.
    a = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path).encode(["x"])
    b = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=64), cache_dir=tmp_path).encode(["x"])
    assert a.shape[1] == 16 and b.shape[1] == 64


def test_concurrent_cached_embedders_do_not_lose_entries(tmp_path):
    # Two CachedEmbedder instances against the same cache_dir simulate two
    # concurrent processes: each loads the store once at construction time,
    # then encodes a different sentence. A naive read-modify-write save (using
    # only the in-memory store loaded at __init__) would have the second
    # writer overwrite the first writer's on-disk addition.
    first = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path)
    second = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path)

    first.encode(["alpha"])
    second.encode(["beta"])

    reloaded = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path)
    assert reloaded.encode(["alpha", "beta"]) is not None
    assert reloaded.n_hits == 2 and reloaded.n_misses == 0  # both entries survived on disk


def test_save_store_writes_atomically_leaving_no_temp_files(tmp_path):
    cached = classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path)
    cached.encode(["alpha"])
    leftover = [p for p in Path(tmp_path).iterdir() if p != cached._path]
    assert leftover == []


# --------------------------------------------------------------------------
# make_embedder factory (used by save/load)
# --------------------------------------------------------------------------
def test_make_embedder_reconstructs_hashing_by_name():
    emb = classifier.HashingEmbedder(dim=128)
    rebuilt = classifier.make_embedder(emb.name)
    assert rebuilt.name == emb.name
    np.testing.assert_allclose(rebuilt.encode(["hello"])[0], emb.encode(["hello"])[0])


# --------------------------------------------------------------------------
# Nearest-centroid head: fit / predict / confidence / threshold
# --------------------------------------------------------------------------
def test_fit_predict_in_sample():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=256), min_similarity=0.0
    ).fit(texts, labels)

    preds = clf.predict(texts)
    assert [p.class_label for p in preds] == labels

    p0 = preds[0]
    assert p0.role == config.ROLE_ASPECT
    assert p0.aspect == "cleanliness"
    assert p0.polarity == config.POLARITY_POSITIVE

    non_aspect = preds[4]
    assert non_aspect.role != config.ROLE_ASPECT
    assert non_aspect.aspect is None
    assert non_aspect.polarity == config.POLARITY_NEUTRAL

    assert all(0.0 <= p.confidence <= 1.0 for p in preds)


def test_fit_stores_31_class_space_even_from_partial_labels():
    # Even when training data covers only a few classes, the classifier reasons
    # over the full controlled label space (centroids exist only for seen ones).
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=64)).fit(texts, labels)
    assert set(clf.classes_) == {"cleanliness|+1", "service_staff|-1", config.NON_ASPECT_CLASS}


def test_threshold_routes_low_similarity_to_non_aspect():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=256), min_similarity=0.9
    ).fit(texts, labels)
    # A string sharing almost no character n-grams with any cluster -> low sim -> non-aspect.
    [pred] = clf.predict(["zzzz qqqq vvvv 9999"])
    assert pred.role != config.ROLE_ASPECT
    assert pred.aspect is None


def test_empty_string_predicts_non_aspect():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=64)).fit(texts, labels)
    [pred] = clf.predict([""])
    assert pred.role != config.ROLE_ASPECT


def test_predict_is_deterministic():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=128), min_similarity=0.0).fit(texts, labels)
    a = clf.predict(texts)
    b = clf.predict(texts)
    assert [(p.class_label, round(p.confidence, 9)) for p in a] == [
        (p.class_label, round(p.confidence, 9)) for p in b
    ]


# --------------------------------------------------------------------------
# Save / load
# --------------------------------------------------------------------------
def test_save_load_round_trip(tmp_path):
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=128), min_similarity=0.0
    ).fit(texts, labels)
    path = tmp_path / "model.npz"
    clf.save(path)
    assert path.exists()

    loaded = classifier.AspectClassifier.load(path)
    assert loaded.embedder.name == clf.embedder.name
    assert list(loaded.classes_) == list(clf.classes_)
    assert [p.class_label for p in loaded.predict(texts)] == [p.class_label for p in clf.predict(texts)]


def test_save_stores_embedder_cache_id(tmp_path):
    # The centroid geometry depends on the embedder's *version*, not just its
    # name, so the artifact must persist cache_id (mirrors the embedding cache).
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=128), min_similarity=0.0
    ).fit(texts, labels)
    path = tmp_path / "model.npz"
    clf.save(path)
    with np.load(path) as data:
        assert "embedder_cache_id" in data.files
        assert str(data["embedder_cache_id"]) == clf.embedder.cache_id


def test_load_matching_cache_id_succeeds_silently(tmp_path, caplog):
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=128), min_similarity=0.0
    ).fit(texts, labels)
    path = tmp_path / "model.npz"
    clf.save(path)

    caplog.clear()
    with caplog.at_level("WARNING"):
        loaded = classifier.AspectClassifier.load(path)
    assert not caplog.records
    assert list(loaded.classes_) == list(clf.classes_)


def test_load_rejects_mismatched_embedder_cache_id(tmp_path):
    # Same declared embedder *name* but a different cache_id (e.g. a
    # sentence-transformers upgrade) must not silently load stale centroids
    # against a new embedding geometry.
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=128), min_similarity=0.0
    ).fit(texts, labels)
    path = tmp_path / "model.npz"
    clf.save(path)

    class _Drifted:
        def __init__(self, name, cache_id):
            self.name = name
            self.cache_id = cache_id
            self._inner = classifier.HashingEmbedder(dim=128)

        def encode(self, sentences):
            return self._inner.encode(sentences)

    drifted = _Drifted(clf.embedder.name, cache_id="drifted-version")
    with pytest.raises(ValueError, match="cache_id"):
        classifier.AspectClassifier.load(path, embedder=drifted)


def test_load_legacy_artifact_without_cache_id_warns_but_loads(tmp_path, caplog):
    # Artifacts saved before this fix have no embedder_cache_id field at all;
    # they must still load (backward compatible) but with a clear warning
    # since compatibility can no longer be verified.
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=128), min_similarity=0.0
    ).fit(texts, labels)
    path = tmp_path / "model.npz"
    clf.save(path)

    with np.load(path) as data:
        legacy_payload = {k: data[k] for k in data.files if k != "embedder_cache_id"}
    np.savez(path, **legacy_payload)

    caplog.clear()
    with caplog.at_level("WARNING"):
        loaded = classifier.AspectClassifier.load(path)
    assert any("cache_id" in rec.message.lower() or "version" in rec.message.lower()
               for rec in caplog.records)
    assert list(loaded.classes_) == list(clf.classes_)


# --------------------------------------------------------------------------
# ModelBackend: the exact P2 backend contract
# --------------------------------------------------------------------------
def test_model_backend_satisfies_backend_label_contract():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=256), min_similarity=0.0
    ).fit(texts, labels)
    backend = classifier.ModelBackend(clf)

    assert backend.name == config.SOURCE_MODEL
    out = backend.classify(texts)
    assert len(out) == len(texts)
    assert all(isinstance(x, evidence.BackendLabel) for x in out)

    first = out[0]
    assert first.role == config.ROLE_ASPECT
    assert first.aspect == "cleanliness"
    assert first.polarity == config.POLARITY_POSITIVE
    assert 0.0 <= first.confidence <= 1.0
    # non-aspect rows carry no aspect
    assert out[4].role != config.ROLE_ASPECT
    assert out[4].aspect is None


def test_aspect_classifier_is_itself_a_valid_backend(sample_reviews_df, oracle):
    # The classifier carries name == "model", so it satisfies the extraction-backend
    # protocol directly and can be passed to extract_evidence (it previously could not).
    data = classifier.build_labeled_occurrences(sample_reviews_df, oracle)
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=1024), min_similarity=0.0
    ).fit(data.texts, data.class_labels)
    assert clf.name == config.SOURCE_MODEL
    ev = evidence.extract_evidence(sample_reviews_df, clf)
    assert set(ev["source"]) == {config.SOURCE_MODEL}


# --------------------------------------------------------------------------
# Training pipeline — labeled occurrences + stratified split
# --------------------------------------------------------------------------
def test_build_labeled_occurrences_from_sample(sample_reviews_df, oracle):
    data = classifier.build_labeled_occurrences(sample_reviews_df, oracle)
    assert len(data.texts) == len(data.class_labels) > 0
    labelset = set(data.class_labels)
    assert config.NON_ASPECT_CLASS in labelset          # openers/closers present
    assert "cleanliness|+1" in labelset
    assert "service_staff|-1" in labelset
    # the claim_gap beach sentence is labeled beach|-1 (subtype is not in the class space)
    idx = data.texts.index(
        "The beach was a 20-minute drive away, not 'on the beach' as advertised."
    )
    assert data.class_labels[idx] == "beach|-1"


def test_stratified_split_covers_every_stratum_and_is_seeded():
    strata = ["a"] * 10 + ["b"] * 10 + ["c"] * 4
    train, test = classifier.stratified_split(strata, test_fraction=0.5, seed=config.RANDOM_SEED)
    assert len(train) + len(test) == len(strata)
    assert set(train).isdisjoint(set(test))
    assert {strata[i] for i in train} == {"a", "b", "c"}   # every stratum in train
    assert {strata[i] for i in test} == {"a", "b", "c"}    # and in test (each has >=2)

    # Reproducible for a fixed seed.
    train2, test2 = classifier.stratified_split(strata, test_fraction=0.5, seed=config.RANDOM_SEED)
    assert train == train2 and test == test2


def test_stratified_split_singleton_stratum_goes_to_train():
    strata = ["a", "a", "a", "solo"]
    train, test = classifier.stratified_split(strata, test_fraction=0.5, seed=1)
    assert strata[3] == "solo" and 3 in train and 3 not in test


# --------------------------------------------------------------------------
# Evaluation metrics (accuracy, per-aspect P/R, confusion)
# --------------------------------------------------------------------------
def test_evaluate_perfect_in_sample():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=512), min_similarity=0.0).fit(texts, labels)
    m = classifier.evaluate(clf, texts, labels)
    assert m.accuracy == 1.0
    assert m.n == len(texts)
    for i, label in enumerate(m.labels):
        assert m.confusion[i][i] == labels.count(label)   # purely diagonal
    for label in set(labels):
        assert m.per_class[label]["precision"] == 1.0
        assert m.per_class[label]["recall"] == 1.0


def test_metrics_reflect_a_single_error():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=512), min_similarity=0.0).fit(texts, labels)
    truth = list(labels)
    truth[0] = "service_staff|-1"          # model still predicts cleanliness|+1 -> 1 error
    m = classifier.evaluate(clf, texts, truth)
    assert m.accuracy == pytest.approx(5 / 6)
    assert m.per_aspect["cleanliness"]["precision"] == pytest.approx(0.5)
    assert m.per_aspect["cleanliness"]["recall"] == pytest.approx(1.0)


def test_metrics_to_dict_is_json_friendly():
    import json
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=256), min_similarity=0.0).fit(texts, labels)
    payload = classifier.evaluate(clf, texts, labels).to_dict()
    json.dumps(payload)  # must not raise
    assert payload["accuracy"] == 1.0
    assert "per_aspect" in payload and "confusion_matrix" in payload


# --------------------------------------------------------------------------
# Novel-sentence generalization benchmark
# --------------------------------------------------------------------------
_INLINE_NOVEL = [
    {"text": "a brand new spotless and clean room", "expected_aspect": "cleanliness",
     "expected_polarity": 1},
    {"text": "the reception staff were absolutely awful", "expected_aspect": "service_staff",
     "expected_polarity": -1},
]


def test_evaluate_novel_shape():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=256), min_similarity=0.0).fit(texts, labels)
    results = classifier.evaluate_novel(clf, novel=_INLINE_NOVEL)
    assert len(results) == len(_INLINE_NOVEL)
    r = results[0]
    assert r.text == _INLINE_NOVEL[0]["text"]
    assert isinstance(r.aspect_correct, bool)
    assert isinstance(r.polarity_correct, bool)
    assert 0.0 <= r.confidence <= 1.0


def test_load_novel_benchmark_schema_and_coverage():
    bench = classifier.load_novel_benchmark()
    assert 100 <= len(bench) <= 150
    assert {b["expected_aspect"] for b in bench} == set(config.ASPECTS)   # every aspect
    assert {b["expected_polarity"] for b in bench} == {config.POLARITY_POSITIVE, config.POLARITY_NEGATIVE}
    assert all(b["text"].strip() for b in bench)
    assert len({b["text"] for b in bench}) == len(bench)                  # no duplicates


def test_evaluate_novel_defaults_to_the_benchmark():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=256), min_similarity=0.0).fit(texts, labels)
    results = classifier.evaluate_novel(clf)  # no novel arg -> loads committed benchmark
    assert len(results) == len(classifier.load_novel_benchmark())


def test_validate_novel_absent_flags_a_present_sentence(sample_reviews_df):
    present = "Spotlessly clean room and an immaculate bathroom."  # verbatim in the sample corpus
    novel = [
        {"text": present, "expected_aspect": "cleanliness", "expected_polarity": 1},
        {"text": "an entirely made-up sentence that appears nowhere", "expected_aspect": "value",
         "expected_polarity": 1},
    ]
    found = classifier.validate_novel_absent(novel, sample_reviews_df)
    assert found == [present]


def test_wilson_interval_is_a_valid_subinterval():
    lo, hi = classifier.wilson_interval(90, 120)
    assert 0.0 <= lo <= 90 / 120 <= hi <= 1.0
    lo2, hi2 = classifier.wilson_interval(900, 1200)  # 10x n, same rate
    assert (hi2 - lo2) < (hi - lo)                     # more data -> tighter interval
    assert classifier.wilson_interval(0, 0) == (0.0, 0.0)


def test_summarize_novel_metrics():
    NR = classifier.NovelResult
    res = [
        NR(text="a", expected_aspect="cleanliness", expected_polarity=1, pred_aspect="cleanliness",
           pred_polarity=1, pred_class_label="cleanliness|+1", confidence=0.9,
           aspect_correct=True, polarity_correct=True, correct=True),
        NR(text="b", expected_aspect="cleanliness", expected_polarity=-1, pred_aspect="service_staff",
           pred_polarity=-1, pred_class_label="service_staff|-1", confidence=0.4,
           aspect_correct=False, polarity_correct=True, correct=False),
    ]
    s = classifier.summarize_novel(res)
    assert s["n"] == 2
    assert s["accuracy"] == 0.5
    assert s["aspect_accuracy"] == 0.5
    assert s["per_aspect_accuracy"]["cleanliness"]["accuracy"] == 0.5
    assert s["per_aspect_accuracy"]["cleanliness"]["support"] == 2
    assert 0.0 <= s["ci95"][0] <= 0.5 <= s["ci95"][1] <= 1.0
    assert abs(s["mean_confidence"] - 0.65) < 1e-9
    assert "confusion" in s


# --------------------------------------------------------------------------
# Confidence calibration analysis
# --------------------------------------------------------------------------
def test_prediction_confidences_pairs():
    texts, labels = _toy_training()
    clf = classifier.AspectClassifier(classifier.HashingEmbedder(dim=512), min_similarity=0.0).fit(texts, labels)
    pairs = classifier.prediction_confidences(clf, texts, labels)
    assert len(pairs) == len(texts)
    assert all(isinstance(c, float) and isinstance(ok, bool) for c, ok in pairs)
    assert all(ok for _, ok in pairs)              # in-sample -> all correct
    assert all(0.0 <= c <= 1.0 for c, _ in pairs)


def test_confidence_report_stats_and_ece():
    pairs = [(0.9, True), (0.8, True), (0.6, False), (0.55, False), (1.0, True)]
    r = classifier.confidence_report(pairs)
    assert r["n"] == 5
    assert r["min"] == 0.55 and r["max"] == 1.0
    assert abs(r["mean"] - (0.9 + 0.8 + 0.6 + 0.55 + 1.0) / 5) < 1e-9
    assert r["median"] == 0.8
    assert r["n_correct"] == 3 and r["n_incorrect"] == 2
    assert 0.0 <= r["ece"] <= 1.0
    assert sum(b["count"] for b in r["histogram"]) == 5
    empty = classifier.confidence_report([])
    assert empty["n"] == 0


# --------------------------------------------------------------------------
# Cache regression — the four required cases (deterministic, independent)
# --------------------------------------------------------------------------
def test_cache_case1_old_cache_without_id_is_invalidated(tmp_path):
    inner = classifier.HashingEmbedder(dim=16)
    # Simulate a pre-versioning cache: an npz with a vector but no __cache_id__.
    key = classifier._cache_key("hello")
    path = tmp_path / (inner.name.replace("/", "__") + ".npz")
    np.savez(path, **{key: inner.encode(["hello"])[0]})
    spy = _CountingEmbedder(classifier.HashingEmbedder(dim=16))
    classifier.CachedEmbedder(spy, cache_dir=tmp_path).encode(["hello"])
    assert spy.n_encoded == 1     # invalidated -> recomputed


def test_cache_case2_matching_id_is_reused(tmp_path):
    classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path).encode(["hello"])
    spy = _CountingEmbedder(classifier.HashingEmbedder(dim=16))
    classifier.CachedEmbedder(spy, cache_dir=tmp_path).encode(["hello"])
    assert spy.n_encoded == 0     # same cache_id -> reused


def test_cache_case3_different_id_is_invalidated(tmp_path):
    class _Stub:
        def __init__(self, cache_id):
            self.name = "stub"
            self.cache_id = cache_id
            self.dim = 8
            self._inner = classifier.HashingEmbedder(dim=8)
        def encode(self, s):
            return self._inner.encode(s)

    classifier.CachedEmbedder(_Stub("id-A"), cache_dir=tmp_path).encode(["hello"])
    stub = _Stub("id-B")            # same name, different cache_id
    c = classifier.CachedEmbedder(stub, cache_dir=tmp_path)
    c.encode(["hello"])
    assert c.n_encoded == 1        # invalidated -> recomputed


def test_cache_case4_fresh_cache_reused_on_second_run(tmp_path):
    classifier.CachedEmbedder(classifier.HashingEmbedder(dim=16), cache_dir=tmp_path).encode(["a", "b"])
    spy = _CountingEmbedder(classifier.HashingEmbedder(dim=16))
    classifier.CachedEmbedder(spy, cache_dir=tmp_path).encode(["a", "b"])
    assert spy.n_encoded == 0     # second run fully served from disk


# --------------------------------------------------------------------------
# Evidence label diff (oracle vs model)
# --------------------------------------------------------------------------
def test_diff_evidence_labels_identical(sample_reviews_df, oracle):
    oracle_ev = evidence.extract_evidence(sample_reviews_df, evidence.OracleBackend(oracle))
    d = classifier.diff_evidence_labels(oracle_ev, oracle_ev.copy())
    assert d["n_shared"] == len(oracle_ev)
    assert d["aspect_polarity_diff"] == 0
    assert d["aspect_polarity_diff_rate"] == 0.0
    assert d["total_diff_rate"] == 0.0


def test_diff_evidence_labels_detects_a_flip(sample_reviews_df, oracle):
    oracle_ev = evidence.extract_evidence(sample_reviews_df, evidence.OracleBackend(oracle))
    flipped = oracle_ev.copy()
    flipped["polarity"] = flipped["polarity"].astype("int64")
    flipped.loc[flipped.index[0], "polarity"] = -flipped.loc[flipped.index[0], "polarity"]
    d = classifier.diff_evidence_labels(oracle_ev, flipped)
    assert d["aspect_polarity_diff"] == 1
    assert d["aspect_polarity_diff_rate"] == pytest.approx(1 / len(oracle_ev))


# --------------------------------------------------------------------------
# Integration — model-built evidence reproduces oracle-built evidence
# --------------------------------------------------------------------------
def test_model_evidence_matches_oracle_on_sample_hashing(sample_reviews_df, oracle):
    data = classifier.build_labeled_occurrences(sample_reviews_df, oracle)
    clf = classifier.AspectClassifier(
        classifier.HashingEmbedder(dim=1024), min_similarity=0.0
    ).fit(data.texts, data.class_labels)
    backend = classifier.ModelBackend(clf)

    model_ev = evidence.extract_evidence(sample_reviews_df, backend)
    oracle_ev = evidence.extract_evidence(sample_reviews_df, evidence.OracleBackend(oracle))

    assert set(model_ev["evidence_id"]) == set(oracle_ev["evidence_id"])
    d = classifier.diff_evidence_labels(oracle_ev, model_ev)
    assert d["aspect_polarity_diff_rate"] == 0.0
    # model backend stamps provenance + a real confidence in [0, 1]
    assert set(model_ev["source"]) == {config.SOURCE_MODEL}
    assert ((model_ev["backend_confidence"] >= 0) & (model_ev["backend_confidence"] <= 1)).all()


# --------------------------------------------------------------------------
# Integration — the REAL sentence-transformer (skips if unavailable)
# --------------------------------------------------------------------------
def _st_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("sentence_transformers") is not None


@pytest.mark.skipif(not _st_available(), reason="sentence-transformers not installed")
def test_sentence_transformer_cache_id_includes_library_version():
    # cache_id must combine model name + a deterministic version token so a library
    # upgrade under the same model name invalidates the cache. Does not load the model.
    e = classifier.SentenceTransformerEmbedder()
    assert e.name == config.SENTENCE_MODEL_NAME
    assert e.cache_id.startswith(config.SENTENCE_MODEL_NAME)
    assert e.cache_id != e.name


@pytest.mark.skipif(not _st_available(), reason="sentence-transformers not installed")
def test_real_model_matches_oracle_on_sample(sample_reviews_df, oracle, tmp_path):
    data = classifier.build_labeled_occurrences(sample_reviews_df, oracle)
    embedder = classifier.CachedEmbedder(
        classifier.SentenceTransformerEmbedder(), cache_dir=tmp_path
    )
    clf = classifier.AspectClassifier(embedder).fit(data.texts, data.class_labels)
    model_ev = evidence.extract_evidence(sample_reviews_df, classifier.ModelBackend(clf))
    oracle_ev = evidence.extract_evidence(sample_reviews_df, evidence.OracleBackend(oracle))
    assert set(model_ev["evidence_id"]) == set(oracle_ev["evidence_id"])
    d = classifier.diff_evidence_labels(oracle_ev, model_ev)
    assert d["aspect_polarity_diff_rate"] == 0.0


@pytest.mark.skipif(not _st_available(), reason="sentence-transformers not installed")
def test_real_corpus_held_out_accuracy_and_diff(real_reviews_df, oracle, tmp_path):
    """The Phase-P3 exit criteria on the real corpus: >=99% held-out accuracy and
    <1% evidence (aspect+polarity) diff vs the oracle. Skips if raw data absent."""
    data = classifier.build_labeled_occurrences(real_reviews_df, oracle)
    train_idx, test_idx = classifier.stratified_split(
        data.texts, test_fraction=config.TEST_SPLIT_FRACTION, seed=config.RANDOM_SEED
    )
    embedder = classifier.CachedEmbedder(
        classifier.SentenceTransformerEmbedder(), cache_dir=tmp_path
    )
    clf = classifier.AspectClassifier(embedder).fit(
        [data.texts[i] for i in train_idx], [data.class_labels[i] for i in train_idx]
    )
    metrics = classifier.evaluate(
        clf, [data.texts[i] for i in test_idx], [data.class_labels[i] for i in test_idx]
    )
    assert metrics.accuracy >= config.CLASSIFIER_ACCURACY_TARGET

    model_ev = evidence.extract_evidence(real_reviews_df, classifier.ModelBackend(clf))
    oracle_ev = evidence.extract_evidence(real_reviews_df, evidence.OracleBackend(oracle))
    d = classifier.diff_evidence_labels(oracle_ev, model_ev)
    assert d["aspect_polarity_diff_rate"] < config.EVIDENCE_DIFF_TARGET


# --------------------------------------------------------------------------
# CLI (stage 04) — end-to-end wiring on the torch-free hashing path
# --------------------------------------------------------------------------
def test_cli_stage04_hashing_writes_all_reports(sample_reviews_df, monkeypatch, tmp_path):
    reviews_path = tmp_path / "reviews.parquet"
    data_io.write_reviews_parquet(sample_reviews_df, reviews_path)
    metrics_out = tmp_path / "metrics.json"
    monkeypatch.setattr(config, "CLASSIFIER_CONFUSION_CSV_PATH", tmp_path / "cm.csv")
    monkeypatch.setattr(config, "CLASSIFIER_CONFUSION_PNG_PATH", tmp_path / "cm.png")
    monkeypatch.setattr(config, "CLASSIFIER_REPORT_MD_PATH", tmp_path / "report.md")

    stage04 = _load_stage04()
    rc = stage04.main([
        "--embedder", "hashing", "--hashing-dim", "1024",
        "--reviews", str(reviews_path),
        "--model-out", str(tmp_path / "model.npz"),
        "--metrics-out", str(metrics_out),
        "--cache-dir", str(tmp_path / "emb"),
        "--test-fraction", "0.5", "--min-similarity", "0.0", "--no-figure",
    ])
    assert rc in (0, 1)  # ran end-to-end (not an input/IO error)

    assert metrics_out.exists()
    payload = json.loads(metrics_out.read_text())
    for key in ("accuracy", "per_aspect", "per_class", "confusion", "novel_sentences",
                "evidence_diff", "benchmark", "targets"):
        assert key in payload
    assert payload["evidence_diff"] is not None
    assert len(payload["novel_sentences"]) == len(classifier.load_novel_benchmark())
    assert "novel_summary" in payload and "confidence" in payload
    assert (tmp_path / "cm.csv").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "model.npz").exists()


def test_cli_stage04_missing_reviews_returns_2(tmp_path):
    stage04 = _load_stage04()
    rc = stage04.main(["--embedder", "hashing", "--reviews", str(tmp_path / "nope.parquet")])
    assert rc == 2
