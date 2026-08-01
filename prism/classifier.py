"""General extraction backend: sentence embeddings + nearest-centroid classifier over a 31-class (aspect x polarity, plus non_aspect) scheme.

Exposes the same backend contract as the oracle (``classify(sentences) -> list[BackendLabel]``).

Public surface:
    make_class_label / parse_class_label
    HashingEmbedder / SentenceTransformerEmbedder / CachedEmbedder / make_embedder
    Prediction / AspectClassifier
    ModelBackend / load_model_backend
    build_labeled_occurrences / stratified_split
    ClassifierMetrics / evaluate
    load_novel_benchmark / validate_novel_absent / NovelResult / evaluate_novel
    summarize_novel / wilson_interval
    prediction_confidences / confidence_report
    diff_evidence_labels
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from prism import config, evidence, forensics
from prism.logging_utils import get_logger

logger = get_logger(__name__)


_LABEL_DELIMITER = "|"


def make_class_label(aspect: Optional[str], polarity: int) -> str:
    """Encode an (aspect, polarity) pair as a class label."""
    if aspect is None or polarity == config.POLARITY_NEUTRAL:
        return config.NON_ASPECT_CLASS
    return f"{aspect}{_LABEL_DELIMITER}{polarity:+d}"


def parse_class_label(label: str) -> tuple[Optional[str], int]:
    """Inverse of :func:`make_class_label`."""
    if label == config.NON_ASPECT_CLASS:
        return (None, config.POLARITY_NEUTRAL)
    aspect, raw_polarity = label.rsplit(_LABEL_DELIMITER, 1)
    return (aspect, int(raw_polarity))


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2-normalize; zero rows stay zero (never divide by zero)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Deterministic char-n-gram hashing embedder — no torch, no downloads."""

    def __init__(self, dim: int = 256, ngram: int = 3) -> None:
        self.dim = int(dim)
        self.ngram = int(ngram)
        self.name = f"hashing-d{self.dim}-n{self.ngram}"
        self.cache_id = self.name

    def encode(self, sentences: list[str]) -> np.ndarray:
        out = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, sentence in enumerate(sentences):
            text = (sentence or "").strip().lower()
            if not text:
                continue
            grams = [text[j:j + self.ngram] for j in range(len(text) - self.ngram + 1)] or [text]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                out[i, int.from_bytes(digest, "big") % self.dim] += 1.0
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    """Lazy wrapper over ``sentence-transformers`` (the real embedding model)."""

    def __init__(self, model_name: str = config.SENTENCE_MODEL_NAME) -> None:
        self.name = model_name
        self._model = None
        self._dim: Optional[int] = None
        try:
            import importlib.metadata as _md

            st_version = _md.version("sentence-transformers")
        except Exception:
            st_version = "unknown"
        self.cache_id = f"{model_name}@st{st_version}"

    def _ensure_model(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading sentence-transformer %s ...", self.name)
            self._model = SentenceTransformer(self.name)
            dim_fn = getattr(self._model, "get_embedding_dimension", None) or \
                self._model.get_sentence_embedding_dimension
            self._dim = int(dim_fn())

    @property
    def dim(self) -> int:
        self._ensure_model()
        return int(self._dim)

    def encode(self, sentences: list[str]) -> np.ndarray:
        self._ensure_model()
        vectors = self._model.encode(
            list(sentences),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def _cache_key(text: str) -> str:
    """Stable per-sentence key for the embedding cache (valid npz field name)."""
    return "s" + hashlib.sha1((text or "").encode("utf-8")).hexdigest()


_CACHE_ID_KEY = "__cache_id__"


class CachedEmbedder:
    """Persistent embedding cache wrapping any embedder."""

    def __init__(self, inner: Any, cache_dir: Union[str, Path, None] = None) -> None:
        self._inner = inner
        self.name = inner.name
        self.cache_id = getattr(inner, "cache_id", inner.name)
        self.cache_dir = Path(cache_dir or config.EMBEDDING_CACHE_DIR)
        safe = self.name.replace("/", "__")
        self._path = self.cache_dir / f"{safe}.npz"
        self._store: dict[str, np.ndarray] = self._load_store()
        self.n_hits = 0
        self.n_misses = 0
        self.n_encoded = 0

    @property
    def dim(self) -> int:
        return self._inner.dim

    def _load_store(self) -> dict[str, np.ndarray]:
        if not self._path.exists():
            return {}
        with np.load(self._path) as data:
            store = {key: data[key] for key in data.files}
        stored_id = store.pop(_CACHE_ID_KEY, None)
        if stored_id is None or str(stored_id) != self.cache_id:
            logger.info(
                "Embedding cache %s has no/mismatched id (want %r); rebuilding.",
                self._path.name, self.cache_id,
            )
            return {}
        return store

    def _save_store(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._store = {**self._load_store(), **self._store}
        payload = dict(self._store)
        payload[_CACHE_ID_KEY] = np.array(self.cache_id)
        fd, tmp_name = tempfile.mkstemp(dir=self.cache_dir, prefix=self._path.stem + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez(handle, **payload)
            os.replace(tmp_name, self._path)
        except BaseException:
            os.unlink(tmp_name)
            raise

    def encode(self, sentences: list[str]) -> np.ndarray:
        sentences = list(sentences)
        keys = [_cache_key(s) for s in sentences]
        self.n_hits += sum(1 for k in keys if k in self._store)
        self.n_misses += sum(1 for k in keys if k not in self._store)
        missing = [s for s, k in zip(sentences, keys) if k not in self._store]
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            self.n_encoded += len(unique_missing)
            vectors = self._inner.encode(unique_missing)
            for text, vector in zip(unique_missing, vectors):
                self._store[_cache_key(text)] = np.asarray(vector, dtype=np.float32)
            self._save_store()
        if not keys:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._store[k] for k in keys]).astype(np.float32)


def make_embedder(name: str) -> Any:
    """Reconstruct an embedder from its ``name`` (used by model load)."""
    if name.startswith("hashing-"):
        _, dim_token, ngram_token = name.split("-")
        return HashingEmbedder(dim=int(dim_token[1:]), ngram=int(ngram_token[1:]))
    return SentenceTransformerEmbedder(name)


@dataclass(frozen=True)
class Prediction:
    """One classified sentence."""

    class_label: str
    role: str
    aspect: Optional[str]
    polarity: int
    confidence: float


class AspectClassifier:
    """Sentence-embedding + nearest-centroid classifier over the 31-class scheme."""

    name: str = config.SOURCE_MODEL

    def __init__(
        self,
        embedder: Any,
        *,
        min_similarity: float = config.MODEL_ASPECT_MIN_SIMILARITY,
        temperature: float = config.MODEL_CONFIDENCE_TEMPERATURE,
    ) -> None:
        self.embedder = embedder
        self.min_similarity = float(min_similarity)
        self.temperature = float(temperature)
        self.classes_: list[str] = []
        self.centroids_: Optional[np.ndarray] = None
        self._non_aspect_idx: Optional[int] = None

    def fit(self, texts: list[str], class_labels: list[str]) -> "AspectClassifier":
        texts = list(texts)
        labels = list(class_labels)
        if len(texts) != len(labels):
            raise ValueError("texts and class_labels must be the same length.")
        embeddings = self.embedder.encode(texts)
        classes = sorted(set(labels))
        centroids = np.zeros((len(classes), embeddings.shape[1]), dtype=np.float32)
        labels_arr = np.asarray(labels)
        for row, cls in enumerate(classes):
            centroids[row] = embeddings[labels_arr == cls].mean(axis=0)
        self.classes_ = classes
        self.centroids_ = _l2_normalize(centroids)
        self._non_aspect_idx = (
            classes.index(config.NON_ASPECT_CLASS)
            if config.NON_ASPECT_CLASS in classes else None
        )
        logger.info(
            "Fitted nearest-centroid head: %d classes over %d training sentences (embedder=%s).",
            len(classes), len(texts), self.embedder.name,
        )
        return self

    def _similarities(self, sentences: list[str]) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("Classifier is not fitted; call fit() first.")
        embeddings = self.embedder.encode(list(sentences))
        return embeddings @ self.centroids_.T

    def predict(self, sentences: list[str]) -> list[Prediction]:
        sims = self._similarities(sentences)
        scaled = sims / self.temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        exp = np.exp(scaled)
        probs = exp / exp.sum(axis=1, keepdims=True)

        predictions: list[Prediction] = []
        for i in range(sims.shape[0]):
            arg = int(np.argmax(sims[i]))
            top_label = self.classes_[arg]
            top_aspect, _ = parse_class_label(top_label)
            top_sim = float(sims[i, arg])

            if top_aspect is not None and top_sim < self.min_similarity:
                final_label = config.NON_ASPECT_CLASS
                conf_idx = self._non_aspect_idx if self._non_aspect_idx is not None else arg
            else:
                final_label = top_label
                conf_idx = arg

            aspect, polarity = parse_class_label(final_label)
            role = config.ROLE_ASPECT if aspect is not None else config.ROLE_UNKNOWN
            confidence = float(np.clip(probs[i, conf_idx], 0.0, 1.0))
            predictions.append(
                Prediction(
                    class_label=final_label,
                    role=role,
                    aspect=aspect,
                    polarity=polarity,
                    confidence=confidence,
                )
            )
        return predictions

    def classify(self, sentences: list[str]) -> list[evidence.BackendLabel]:
        """Backend contract: one :class:`prism.evidence.BackendLabel` per sentence."""
        return [
            evidence.BackendLabel(
                role=p.role,
                aspect=p.aspect,
                polarity=p.polarity,
                confidence=p.confidence,
                subtype=None,
            )
            for p in self.predict(sentences)
        ]

    def save(self, path: Union[str, Path, None] = None) -> Path:
        if self.centroids_ is None:
            raise RuntimeError("Cannot save an unfitted classifier.")
        out = Path(path or config.CLASSIFIER_MODEL_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            centroids=self.centroids_,
            classes=np.array(self.classes_),
            embedder_name=np.array(self.embedder.name),
            embedder_cache_id=np.array(getattr(self.embedder, "cache_id", self.embedder.name)),
            min_similarity=np.array(self.min_similarity),
            temperature=np.array(self.temperature),
        )
        logger.info("Saved classifier (%d classes) to %s", len(self.classes_), out)
        return out

    @classmethod
    def load(
        cls, path: Union[str, Path, None] = None, embedder: Any = None
    ) -> "AspectClassifier":
        p = Path(path or config.CLASSIFIER_MODEL_PATH)
        if not p.exists():
            raise FileNotFoundError(
                f"Classifier model not found at {p}. Train it with "
                f"scripts/04_train_eval.py."
            )
        with np.load(p) as data:
            classes = [str(c) for c in data["classes"].tolist()]
            embedder_name = str(data["embedder_name"])
            resolved_embedder = embedder if embedder is not None else make_embedder(embedder_name)
            resolved_cache_id = getattr(resolved_embedder, "cache_id", resolved_embedder.name)
            if "embedder_cache_id" not in data.files:
                logger.warning(
                    "Classifier artifact %s has no embedder cache_id metadata "
                    "(pre-versioning format); cannot verify it matches the current "
                    "embedder version (%s). Retrain with scripts/04_train_eval.py "
                    "if predictions look wrong.",
                    p, resolved_cache_id,
                )
            else:
                stored_cache_id = str(data["embedder_cache_id"])
                if stored_cache_id != resolved_cache_id:
                    raise ValueError(
                        f"Classifier artifact {p} was trained with embedder cache_id "
                        f"{stored_cache_id!r} but the current embedder resolves to "
                        f"{resolved_cache_id!r}. The centroids are not compatible with "
                        f"this embedding geometry — retrain with scripts/04_train_eval.py "
                        f"or restore the matching embedder version."
                    )
            model = cls(
                resolved_embedder,
                min_similarity=float(data["min_similarity"]),
                temperature=float(data["temperature"]),
            )
            model.classes_ = classes
            model.centroids_ = data["centroids"].astype(np.float32)
        model._non_aspect_idx = (
            classes.index(config.NON_ASPECT_CLASS)
            if config.NON_ASPECT_CLASS in classes else None
        )
        return model


class ModelBackend:
    """Phase P3 backend: the embedding classifier, interchangeable with the oracle."""

    name: str = config.SOURCE_MODEL

    def __init__(self, classifier: AspectClassifier) -> None:
        self._classifier = classifier

    @property
    def classifier(self) -> AspectClassifier:
        return self._classifier

    def classify(self, sentences: list[str]) -> list[evidence.BackendLabel]:
        return self._classifier.classify(sentences)


def load_model_backend(
    model_path: Union[str, Path, None] = None,
    embedder: Any = None,
    use_cache: bool = True,
) -> ModelBackend:
    """Load a trained classifier as a :class:`ModelBackend`."""
    clf = AspectClassifier.load(model_path, embedder=embedder)
    if use_cache and embedder is None:
        clf.embedder = CachedEmbedder(clf.embedder)
    return ModelBackend(clf)


@dataclass
class LabeledOccurrences:
    """Sentence occurrences with their oracle-derived 31-class labels."""

    texts: list[str]
    class_labels: list[str]

    def __len__(self) -> int:
        return len(self.texts)


def build_labeled_occurrences(
    reviews: pd.DataFrame, oracle: forensics.Oracle
) -> LabeledOccurrences:
    """Decompose every review into (sentence, 31-class label) pairs via the oracle."""
    if "review_text" not in reviews.columns:
        raise ValueError("Reviews frame is missing 'review_text'.")
    texts: list[str] = []
    labels: list[str] = []
    for row in reviews.itertuples(index=False):
        for sentence in forensics.split_sentences(row.review_text):
            tag = forensics.tag_sentence(sentence, oracle)
            texts.append(sentence)
            if tag.role == config.ROLE_ASPECT:
                labels.append(make_class_label(tag.aspect, tag.polarity))
            else:
                labels.append(config.NON_ASPECT_CLASS)
    logger.info(
        "Built %d labeled sentence occurrences (%d unique).",
        len(texts), len(set(texts)),
    )
    return LabeledOccurrences(texts=texts, class_labels=labels)


def stratified_split(
    strata: list[str], test_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split occurrence indices into (train, test), stratified by ``strata``."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, value in enumerate(strata):
        groups.setdefault(value, []).append(i)

    train: list[int] = []
    test: list[int] = []
    for value in sorted(groups):
        indices = np.array(groups[value])
        indices = indices[rng.permutation(len(indices))]
        n_test = int(round(test_fraction * len(indices)))
        n_test = min(n_test, len(indices) - 1)
        test.extend(int(i) for i in indices[:n_test])
        train.extend(int(i) for i in indices[n_test:])
    train.sort()
    test.sort()
    return train, test


def _precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


@dataclass
class ClassifierMetrics:
    """Occurrence-level agreement of the classifier with oracle labels."""

    accuracy: float
    n: int
    labels: list[str]
    confusion: list[list[int]]
    per_class: dict[str, dict]
    per_aspect: dict[str, dict]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "n": self.n,
            "labels": self.labels,
            "confusion_matrix": self.confusion,
            "per_class": self.per_class,
            "per_aspect": self.per_aspect,
        }


def evaluate(
    clf: AspectClassifier, texts: list[str], true_labels: list[str]
) -> ClassifierMetrics:
    """Score predictions against oracle labels (oracle agreement / fidelity)."""
    predictions = [p.class_label for p in clf.predict(list(texts))]
    truth = list(true_labels)
    n = len(truth)
    correct = sum(1 for t, p in zip(truth, predictions) if t == p)
    accuracy = correct / n if n else 0.0

    labels = sorted(set(truth) | set(predictions))
    index = {label: i for i, label in enumerate(labels)}
    confusion = [[0] * len(labels) for _ in labels]
    for t, p in zip(truth, predictions):
        confusion[index[t]][index[p]] += 1

    per_class: dict[str, dict] = {}
    for label in labels:
        i = index[label]
        tp = confusion[i][i]
        fp = sum(confusion[r][i] for r in range(len(labels))) - tp
        fn = sum(confusion[i]) - tp
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        per_class[label] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": sum(confusion[i]),
        }

    truth_aspect = [parse_class_label(t)[0] for t in truth]
    pred_aspect = [parse_class_label(p)[0] for p in predictions]
    per_aspect: dict[str, dict] = {}
    for aspect in config.ASPECTS:
        tp = sum(1 for t, p, ta in zip(truth, predictions, truth_aspect)
                 if ta == aspect and t == p)
        predicted = sum(1 for pa in pred_aspect if pa == aspect)
        actual = sum(1 for ta in truth_aspect if ta == aspect)
        precision, recall, f1 = _precision_recall_f1(tp, predicted - tp, actual - tp)
        per_aspect[aspect] = {
            "precision": precision, "recall": recall, "f1": f1, "support": actual,
        }

    logger.info("Oracle agreement on %d occurrences: accuracy=%.4f.", n, accuracy)
    return ClassifierMetrics(
        accuracy=accuracy, n=n, labels=labels, confusion=confusion,
        per_class=per_class, per_aspect=per_aspect,
    )


def load_novel_benchmark(path: Union[str, Path, None] = None) -> list[dict]:
    """Load the committed novel-sentence benchmark (generalization probe)."""
    p = Path(path or config.NOVEL_BENCHMARK_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Novel benchmark not found at {p}.")
    with p.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Novel benchmark at {p} must be a non-empty JSON list.")
    out: list[dict] = []
    seen: set[str] = set()
    for i, row in enumerate(raw):
        text = str(row.get("text", "")).strip()
        aspect = row.get("aspect")
        polarity = row.get("polarity")
        if not text:
            raise ValueError(f"Novel benchmark row {i}: empty text.")
        if aspect not in config.ASPECT_SET:
            raise ValueError(f"Novel benchmark row {i}: aspect {aspect!r} not in vocabulary.")
        if polarity not in (config.POLARITY_POSITIVE, config.POLARITY_NEGATIVE):
            raise ValueError(f"Novel benchmark row {i}: polarity {polarity!r} must be +1/-1.")
        if text in seen:
            raise ValueError(f"Novel benchmark row {i}: duplicate text {text!r}.")
        seen.add(text)
        out.append({"text": text, "expected_aspect": aspect, "expected_polarity": int(polarity)})
    return out


def validate_novel_absent(novel: list[dict], reviews: pd.DataFrame) -> list[str]:
    """Return the benchmark texts that actually occur in the corpus (should be empty)."""
    corpus: set[str] = set()
    for text in reviews["review_text"]:
        corpus.update(forensics.split_sentences(text))
    return [item["text"] for item in novel if item["text"] in corpus]


@dataclass
class NovelResult:
    """One hand-written novel sentence scored against a human expectation."""

    text: str
    expected_aspect: Optional[str]
    expected_polarity: int
    pred_aspect: Optional[str]
    pred_polarity: int
    pred_class_label: str
    confidence: float
    aspect_correct: bool
    polarity_correct: bool
    correct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "expected_aspect": self.expected_aspect,
            "expected_polarity": self.expected_polarity,
            "predicted_aspect": self.pred_aspect,
            "predicted_polarity": self.pred_polarity,
            "predicted_class": self.pred_class_label,
            "confidence": self.confidence,
            "aspect_correct": self.aspect_correct,
            "polarity_correct": self.polarity_correct,
            "correct": self.correct,
        }


def evaluate_novel(
    clf: AspectClassifier, novel: Optional[list[dict]] = None
) -> list[NovelResult]:
    """Classify the novel-sentence benchmark. Defaults to the committed benchmark."""
    if novel is None:
        novel = load_novel_benchmark()
    predictions = clf.predict([item["text"] for item in novel])
    results: list[NovelResult] = []
    for item, pred in zip(novel, predictions):
        expected_aspect = item["expected_aspect"]
        expected_polarity = item["expected_polarity"]
        aspect_correct = pred.aspect == expected_aspect
        polarity_correct = pred.polarity == expected_polarity
        results.append(
            NovelResult(
                text=item["text"],
                expected_aspect=expected_aspect,
                expected_polarity=expected_polarity,
                pred_aspect=pred.aspect,
                pred_polarity=pred.polarity,
                pred_class_label=pred.class_label,
                confidence=pred.confidence,
                aspect_correct=aspect_correct,
                polarity_correct=polarity_correct,
                correct=aspect_correct and polarity_correct,
            )
        )
    return results


def wilson_interval(
    k: int, n: int, z: float = config.NOVEL_CI_Z
) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def summarize_novel(results: list[NovelResult]) -> dict[str, Any]:
    """Aggregate benchmark results: accuracy (+95% CI), per-aspect accuracy, confusion, confidence."""
    n = len(results)
    n_correct = sum(1 for r in results if r.correct)
    accuracy = n_correct / n if n else 0.0
    ci_low, ci_high = wilson_interval(n_correct, n)

    per_aspect: dict[str, dict] = {}
    for aspect in config.ASPECTS:
        subset = [r for r in results if r.expected_aspect == aspect]
        support = len(subset)
        acc = sum(1 for r in subset if r.correct) / support if support else 0.0
        per_aspect[aspect] = {"accuracy": acc, "support": support}

    def _pa(a: Optional[str]) -> str:
        return a if a is not None else config.NON_ASPECT_CLASS
    confusion: dict[str, dict[str, int]] = {}
    for r in results:
        row = confusion.setdefault(r.expected_aspect, {})
        key = _pa(r.pred_aspect)
        row[key] = row.get(key, 0) + 1

    confidences = [r.confidence for r in results]
    return {
        "n": n,
        "accuracy": accuracy,
        "ci95": [ci_low, ci_high],
        "aspect_accuracy": sum(1 for r in results if r.aspect_correct) / n if n else 0.0,
        "polarity_accuracy": sum(1 for r in results if r.polarity_correct) / n if n else 0.0,
        "per_aspect_accuracy": per_aspect,
        "confusion": confusion,
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
    }


def prediction_confidences(
    clf: AspectClassifier, texts: list[str], true_labels: list[str]
) -> list[tuple[float, bool]]:
    """Return (confidence, correct) per item — the raw input to calibration analysis."""
    preds = clf.predict(list(texts))
    return [(float(p.confidence), p.class_label == t) for p, t in zip(preds, true_labels)]


def confidence_report(pairs: list[tuple[float, bool]], n_bins: int = 10) -> dict[str, Any]:
    """Confidence distribution + calibration (reliability histogram, ECE) for (confidence, correct) pairs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    confs = [c for c, _ in pairs]
    correct = [ok for _, ok in pairs]
    n_correct = sum(correct)
    n_incorrect = n - n_correct

    histogram: list[dict] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = [(c, ok) for c, ok in pairs if (lo <= c < hi) or (b == n_bins - 1 and c == hi)]
        count = len(in_bin)
        acc = sum(1 for _, ok in in_bin if ok) / count if count else 0.0
        mean_conf = sum(c for c, _ in in_bin) / count if count else 0.0
        if count:
            ece += (count / n) * abs(acc - mean_conf)
        histogram.append({
            "lo": lo, "hi": hi, "count": count,
            "accuracy": acc, "mean_confidence": mean_conf,
        })

    return {
        "n": n,
        "mean": float(np.mean(confs)),
        "median": float(statistics.median(confs)),
        "min": float(min(confs)),
        "max": float(max(confs)),
        "n_correct": n_correct,
        "n_incorrect": n_incorrect,
        "mean_confidence_correct": float(np.mean([c for c, ok in pairs if ok])) if n_correct else None,
        "mean_confidence_incorrect": float(np.mean([c for c, ok in pairs if not ok])) if n_incorrect else None,
        "ece": ece,
        "degenerate": n_incorrect == 0 or n_correct == 0,
        "histogram": histogram,
    }


def diff_evidence_labels(
    oracle_ev: pd.DataFrame, model_ev: pd.DataFrame
) -> dict[str, Any]:
    """Compare two evidence tables built by different backends, keyed by evidence_id."""
    oracle_ix = oracle_ev.set_index("evidence_id")
    model_ix = model_ev.set_index("evidence_id")
    oracle_ids = set(oracle_ix.index)
    model_ids = set(model_ix.index)
    shared = sorted(oracle_ids & model_ids)
    union = oracle_ids | model_ids
    n_shared = len(shared)
    n_union = len(union)

    def _pairs(df: pd.DataFrame, with_subtype: bool) -> list[tuple]:
        aspect = df.loc[shared, "aspect"].astype("string").fillna("<NA>")
        polarity = df.loc[shared, "polarity"].astype("int64")
        if not with_subtype:
            return list(zip(aspect, polarity))
        subtype = df.loc[shared, "subtype"].astype("string").fillna("<NA>")
        return list(zip(aspect, polarity, subtype))

    ap_diff = sum(1 for a, b in zip(_pairs(oracle_ix, False), _pairs(model_ix, False)) if a != b)
    full_diff = sum(1 for a, b in zip(_pairs(oracle_ix, True), _pairs(model_ix, True)) if a != b)
    row_set_diff = len(oracle_ids ^ model_ids)

    return {
        "n_oracle": len(oracle_ids),
        "n_model": len(model_ids),
        "n_shared": n_shared,
        "n_oracle_only": len(oracle_ids - model_ids),
        "n_model_only": len(model_ids - oracle_ids),
        "row_set_diff": row_set_diff,
        "row_set_diff_rate": row_set_diff / n_union if n_union else 0.0,
        "aspect_polarity_diff": ap_diff,
        "aspect_polarity_diff_rate": ap_diff / n_shared if n_shared else 0.0,
        "full_label_diff": full_diff,
        "full_label_diff_rate": full_diff / n_shared if n_shared else 0.0,
        "total_diff": ap_diff + row_set_diff,
        "total_diff_rate": (ap_diff + row_set_diff) / n_union if n_union else 0.0,
    }
