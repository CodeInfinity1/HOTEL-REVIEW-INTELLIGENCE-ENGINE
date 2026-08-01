"""Stage 04 — Train + evaluate the embedding classifier: reads reviews.parquet + the
oracle, writes classifier metrics/report to evaluation/reports/ and the trained
model + embedding cache to data/cache/."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import classifier, data_io, evidence, forensics

logger = get_logger("prism.stage04")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train + evaluate the general embedding classifier.")
    parser.add_argument("--embedder", choices=["model", "hashing"], default="model",
                        help="Embedding backend: 'model' (sentence-transformer, default) or "
                             "'hashing' (deterministic, offline fallback).")
    parser.add_argument("--reviews", type=Path, default=None,
                        help=f"Reviews parquet (default: {config.REVIEWS_PARQUET_PATH}).")
    parser.add_argument("--oracle", type=Path, default=None,
                        help=f"Oracle CSV / label source (default: {config.ORACLE_MAP_PATH}).")
    parser.add_argument("--model-out", type=Path, default=None,
                        help=f"Trained model artifact (default: {config.CLASSIFIER_MODEL_PATH}).")
    parser.add_argument("--metrics-out", type=Path, default=None,
                        help=f"Metrics JSON (default: {config.CLASSIFIER_METRICS_PATH}).")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help=f"Embedding cache dir (default: {config.EMBEDDING_CACHE_DIR}).")
    parser.add_argument("--test-fraction", type=float, default=config.TEST_SPLIT_FRACTION)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--min-similarity", type=float, default=config.MODEL_ASPECT_MIN_SIMILARITY)
    parser.add_argument("--hashing-dim", type=int, default=512,
                        help="Vector dim when --embedder hashing (default: 512).")
    parser.add_argument("--no-rebuild-evidence", action="store_true",
                        help="Skip rebuilding evidence from the model and diffing against the oracle.")
    parser.add_argument("--no-figure", action="store_true",
                        help="Do not attempt to render the confusion-matrix PNG.")
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    return parser


def _write_confusion_csv(labels: list[str], matrix: list[list[int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + row)


def _try_write_confusion_png(labels: list[str], matrix: list[list[int]], path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not available; skipping confusion-matrix PNG (CSV still written).")
        return False

    data = np.array(matrix, dtype=float)
    shown = np.log10(data + 1.0)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(shown, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Classifier confusion matrix (oracle agreement, occurrence-level; log10(count+1))")
    fig.colorbar(im, ax=ax, label="log10(count + 1)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def _try_write_confidence_plots(confidence: dict, hist_path: Path, reliability_path: Path) -> tuple:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available; skipping confidence plots.")
        return (False, False)

    occ = confidence["occurrence_level"]
    nov = confidence["novel_benchmark"]

    centers = [(b["lo"] + b["hi"]) / 2 for b in occ["histogram"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([c - 0.02 for c in centers], [b["count"] for b in occ["histogram"]],
           width=0.04, label=f"occurrence-level (n={occ['n']:,})", color="#4c72b0")
    ax.bar([c + 0.02 for c in centers], [b["count"] for b in nov["histogram"]],
           width=0.04, label=f"novel benchmark (n={nov['n']})", color="#dd8452")
    ax.set_yscale("log")
    ax.set_xlabel("softmax confidence")
    ax.set_ylabel("count (log scale)")
    ax.set_title("Prediction-confidence distribution")
    ax.legend()
    fig.tight_layout()
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hist_path, dpi=140)
    plt.close(fig)

    bins = [b for b in nov["histogram"] if b["count"] > 0]
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    if bins:
        ax2.scatter([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins],
                    s=[max(20, b["count"] * 8) for b in bins], color="#dd8452", alpha=0.8,
                    label="novel bins (size ∝ count)")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("mean confidence")
    ax2.set_ylabel("accuracy")
    ax2.set_title(f"Reliability — novel benchmark (ECE={nov.get('ece', 0):.3f})")
    ax2.legend(loc="upper left")
    fig2.tight_layout()
    fig2.savefig(reliability_path, dpi=140)
    plt.close(fig2)
    return (True, True)


def _polarity_str(polarity) -> str:
    return "+1" if polarity == config.POLARITY_POSITIVE else ("-1" if polarity == config.POLARITY_NEGATIVE else "0")


def _render_report_md(payload: dict) -> str:
    lines: list[str] = []
    lines.append("# Classifier Report — PRISM Phase P3")
    lines.append("")
    lines.append(
        "The general embedding classifier (sentence-transformer + nearest-centroid) "
        "as a drop-in replacement for the forensic oracle. Every number below is "
        "regenerated by `scripts/04_train_eval.py`."
    )
    lines.append("")
    lines.append("## Evaluation (what these numbers mean)")
    lines.append("")
    lines.append(
        "Two distinct things are measured. **Oracle fidelity** (below) uses an "
        "occurrence-level split and reports agreement with the oracle's labels. "
        "Because the corpus is template-composed, identical template sentences "
        "appear in both train and test — this is expected and follows the "
        "execution plan; the metric measures how faithfully the classifier can "
        "*replace* the oracle backend, not generalization to unseen language. "
        "**Generalization** is measured separately by the hand-written "
        "novel-sentence benchmark (all sentences verbatim-absent from the corpus)."
    )
    lines.append("")

    model = payload["model"]
    data = payload["dataset"]
    lines.append("## Model")
    lines.append("")
    lines.append(f"- Embedder: `{model['embedder']}`  (head: {model['head']}, {model['n_classes']} classes)")
    lines.append(f"- Similarity floor: {model['min_similarity']} | temperature: {model['temperature']}")
    lines.append(f"- Split: {int((1 - model['test_fraction']) * 100)}% train / "
                 f"{int(model['test_fraction'] * 100)}% test at sentence-occurrence level, "
                 f"seed {model['seed']}")
    lines.append("")
    lines.append("## Dataset")
    lines.append("")
    lines.append(f"- Reviews: **{data['n_reviews']:,}** | sentence occurrences: **{data['n_occurrences']:,}** "
                 f"| unique sentences: **{data['n_unique_sentences']}**")
    lines.append(f"- Train occurrences: {data['n_train']:,} | test (evaluation) occurrences: {data['n_test']:,}")
    lines.append("")

    targets = payload["targets"]
    lines.append("## Oracle fidelity — occurrence-level agreement (aspect + polarity)")
    lines.append("")
    lines.append(f"- **Agreement with oracle labels: {payload['accuracy']:.4%}**  "
                 f"(target ≥ {config.CLASSIFIER_ACCURACY_TARGET:.0%} → "
                 f"{'PASS' if targets['accuracy_met'] else 'FAIL'})")
    lines.append("")
    lines.append("### Per-aspect precision / recall / F1 (support)")
    lines.append("")
    lines.append("| aspect | precision | recall | f1 | support |")
    lines.append("|--------|----------:|-------:|---:|--------:|")
    for aspect in config.ASPECTS:
        m = payload["per_aspect"][aspect]
        lines.append(f"| {aspect} | {m['precision']:.4f} | {m['recall']:.4f} | "
                     f"{m['f1']:.4f} | {m['support']:,} |")
    lines.append("")

    ns = payload["novel_summary"]
    lo, hi = ns["ci95"]
    lines.append("## Generalization — novel-sentence benchmark")
    lines.append("")
    lines.append(
        f"A benchmark of **{ns['n']} hand-written sentences**, every one verbatim-absent "
        "from the corpus (validated before scoring), spanning all 15 aspects and both "
        "polarities in varied styles (paraphrase, negation, informal, short, long). This "
        "is the honest generalization signal — the model never trained on this phrasing."
    )
    lines.append("")
    lines.append(f"- **Full (aspect+polarity) accuracy: {ns['accuracy']:.1%}**  "
                 f"(Wilson 95% CI {lo:.1%}–{hi:.1%}, n={ns['n']})")
    lines.append(f"- Aspect-only accuracy: {ns['aspect_accuracy']:.1%} | "
                 f"polarity accuracy: {ns['polarity_accuracy']:.1%} | "
                 f"mean confidence: {ns['mean_confidence']:.3f}")
    lines.append("")
    lines.append("### Per-aspect accuracy on the novel benchmark")
    lines.append("")
    lines.append("| aspect | accuracy | support |")
    lines.append("|--------|---------:|--------:|")
    for aspect in config.ASPECTS:
        pa = ns["per_aspect_accuracy"][aspect]
        lines.append(f"| {aspect} | {pa['accuracy']:.0%} | {pa['support']} |")
    lines.append("")
    errs = [n for n in payload["novel_sentences"] if not n["correct"]]
    if errs:
        lines.append(f"### Misclassified ({len(errs)}/{ns['n']}) — examples")
        lines.append("")
        lines.append("| sentence | expected | predicted | conf |")
        lines.append("|----------|----------|-----------|-----:|")
        for n in errs[:15]:
            exp = f"{n['expected_aspect']}/{_polarity_str(n['expected_polarity'])}"
            got = f"{n['predicted_aspect']}/{_polarity_str(n['predicted_polarity'])}"
            text = n["text"] if len(n["text"]) <= 55 else n["text"][:52] + "..."
            lines.append(f"| {text} | {exp} | {got} | {n['confidence']:.3f} |")
        if len(errs) > 15:
            lines.append(f"| … and {len(errs) - 15} more (see classifier_metrics.json) | | | |")
        lines.append("")
    lines.append(
        "Every per-sentence prediction and the aspect-level confusion are in "
        "`classifier_metrics.json`. n is modest — read the interval, not just the point "
        "estimate. Expanding this benchmark is future work."
    )
    lines.append("")

    conf = payload["confidence"]
    lines.append("## Confidence calibration")
    lines.append("")
    for label, key in (("Oracle agreement (occurrence-level)", "occurrence_level"),
                        ("Novel benchmark", "novel_benchmark")):
        c = conf[key]
        lines.append(f"### {label} (n={c['n']:,})")
        lines.append("")
        lines.append(f"- mean {c['mean']:.3f} | median {c['median']:.3f} | "
                     f"min {c['min']:.3f} | max {c['max']:.3f}")
        mc, mi = c.get("mean_confidence_correct"), c.get("mean_confidence_incorrect")
        tail = f" | when wrong: {mi:.3f}" if mi is not None else " | (no incorrect predictions)"
        cm = f"{mc:.3f}" if mc is not None else "n/a"
        lines.append(f"- mean confidence when correct: {cm}{tail}")
        if c.get("degenerate"):
            lines.append(f"- ECE {c['ece']:.3f} — **degenerate**: every prediction is correct, so "
                         "this equals (1 − mean confidence), i.e. under-confidence, not miscalibration.")
        else:
            lines.append(f"- Expected Calibration Error (ECE): {c['ece']:.3f}")
        lines.append("")
    lines.append("Figures: `classifier_confidence_histogram.png`, `classifier_reliability.png`.")
    lines.append("")

    diff = payload.get("evidence_diff")
    if diff:
        lines.append("## Oracle ↔ model evidence diff")
        lines.append("")
        lines.append(f"- Rows emitted — oracle: {diff['n_oracle']:,} | model: {diff['n_model']:,} "
                     f"| shared: {diff['n_shared']:,}")
        lines.append(f"- Row-set difference: {diff['row_set_diff']:,} ({diff['row_set_diff_rate']:.4%})")
        lines.append(f"- **(aspect, polarity) label diff: {diff['aspect_polarity_diff']:,} "
                     f"({diff['aspect_polarity_diff_rate']:.4%})**  "
                     f"(target < {config.EVIDENCE_DIFF_TARGET:.0%} → "
                     f"{'PASS' if targets['diff_met'] else 'FAIL'})")
        lines.append(f"- Full-label diff (incl. oracle-only `subtype`): {diff['full_label_diff']:,} "
                     f"({diff['full_label_diff_rate']:.4%})")
        lines.append("")
        lines.append(
            "> `subtype` (`claim_gap`) is oracle-only optional metadata and is not part "
            "of the 31-class target, so it accounts for the full-label diff; the "
            "classifier's own labels (aspect + polarity) are what the exit criterion measures."
        )
        lines.append("")

    bench = payload["benchmark"]
    lines.append("## Benchmark")
    lines.append("")
    lines.append(f"- Training: {bench['train_seconds']:.2f}s | evaluation: {bench['eval_seconds']:.2f}s "
                 f"| inference: {bench['inference_ms_per_sentence']:.4f} ms/sentence")
    lines.append(f"- Embedding cache: {bench['cache_unique_encoded']:,} unique sentences encoded "
                 f"for {bench['cache_lookups']:,} lookups "
                 f"({bench['cache_avoided_rate']:.2%} of lookups served from cache) "
                 f"→ {bench['cache_bytes']:,} bytes on disk")
    lines.append("")
    return "\n".join(lines)


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)
    config.ensure_directories()

    try:
        reviews = data_io.load_reviews(args.reviews)
        oracle = forensics.load_oracle(args.oracle)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Train/eval setup failed: %s", exc)
        return 2

    if args.embedder == "hashing":
        base_embedder = classifier.HashingEmbedder(dim=args.hashing_dim)
    else:
        base_embedder = classifier.SentenceTransformerEmbedder(config.SENTENCE_MODEL_NAME)
    embedder = classifier.CachedEmbedder(base_embedder, cache_dir=args.cache_dir)

    data = classifier.build_labeled_occurrences(reviews, oracle)
    train_idx, test_idx = classifier.stratified_split(
        data.texts, test_fraction=args.test_fraction, seed=args.seed
    )
    train_texts = [data.texts[i] for i in train_idx]
    train_labels = [data.class_labels[i] for i in train_idx]
    test_texts = [data.texts[i] for i in test_idx]
    test_labels = [data.class_labels[i] for i in test_idx]

    clf = classifier.AspectClassifier(embedder, min_similarity=args.min_similarity)
    t0 = time.perf_counter()
    try:
        clf.fit(train_texts, train_labels)
    except ModuleNotFoundError as exc:
        logger.error(
            "Train/eval setup failed: %s (the '%s' embedder needs sentence-transformers; "
            "install requirements-classifier.txt or pass --embedder hashing).",
            exc, args.embedder,
        )
        return 2
    train_seconds = time.perf_counter() - t0

    model_path = clf.save(args.model_out)

    t1 = time.perf_counter()
    metrics = classifier.evaluate(clf, test_texts, test_labels)
    eval_seconds = time.perf_counter() - t1

    benchmark = classifier.load_novel_benchmark()
    present = classifier.validate_novel_absent(benchmark, reviews)
    if present:
        logger.error("%d benchmark sentence(s) are NOT absent from the corpus: %s",
                     len(present), present[:3])
        return 2
    logger.info("Novel benchmark: %d sentences, all verbatim-absent from the corpus.", len(benchmark))
    novel_results = classifier.evaluate_novel(clf, benchmark)
    novel = [r.to_dict() for r in novel_results]
    novel_summary = classifier.summarize_novel(novel_results)

    occ_pairs = classifier.prediction_confidences(clf, test_texts, test_labels)
    novel_pairs = [(r.confidence, r.correct) for r in novel_results]
    confidence = {
        "occurrence_level": classifier.confidence_report(occ_pairs),
        "novel_benchmark": classifier.confidence_report(novel_pairs),
    }

    diff = None
    if not args.no_rebuild_evidence:
        model_ev = evidence.extract_evidence(reviews, classifier.ModelBackend(clf))
        oracle_ev = evidence.extract_evidence(reviews, evidence.OracleBackend(oracle))
        diff = classifier.diff_evidence_labels(oracle_ev, model_ev)

    accuracy_met = metrics.accuracy >= config.CLASSIFIER_ACCURACY_TARGET
    diff_met = diff is None or diff["aspect_polarity_diff_rate"] < config.EVIDENCE_DIFF_TARGET

    cache_path = embedder._path
    cache_bytes = cache_path.stat().st_size if cache_path.exists() else 0
    n_lookups = embedder.n_hits + embedder.n_misses
    cache_avoided_rate = (n_lookups - embedder.n_encoded) / n_lookups if n_lookups else 0.0
    payload = {
        "model": {
            "embedder": embedder.name,
            "head": "nearest_centroid",
            "n_classes": config.N_CLASSES,
            "min_similarity": args.min_similarity,
            "temperature": clf.temperature,
            "seed": args.seed,
            "test_fraction": args.test_fraction,
            "model_artifact": str(model_path),
        },
        "dataset": {
            "n_reviews": int(len(reviews)),
            "n_occurrences": len(data),
            "n_unique_sentences": len(set(data.texts)),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "n_classes_trained": len(clf.classes_),
        },
        "evaluation": {
            "metric": "oracle_agreement_occurrence_level",
            "split": "sentence-occurrence level, stratified by template",
            "measures": "fidelity to the oracle as a backend replacement, NOT generalization",
            "note": (
                "'accuracy' is agreement with oracle labels on the evaluation "
                "occurrences. The corpus is template-composed, so identical template "
                "sentences appear in both train and test by design (per the execution "
                "plan). Generalization is measured separately by 'novel_summary' / "
                f"'novel_sentences' ({len(benchmark)} sentences, verbatim-absent from "
                "the corpus); see also 'confidence'."
            ),
        },
        "accuracy": metrics.accuracy,
        "per_aspect": metrics.per_aspect,
        "per_class": metrics.per_class,
        "confusion": {"labels": metrics.labels, "matrix": metrics.confusion},
        "novel_summary": novel_summary,
        "novel_sentences": novel,
        "confidence": confidence,
        "evidence_diff": diff,
        "benchmark": {
            "train_seconds": train_seconds,
            "eval_seconds": eval_seconds,
            "inference_ms_per_sentence": (eval_seconds / len(test_idx) * 1000.0) if test_idx else 0.0,
            "cache_lookups": n_lookups,
            "cache_unique_encoded": embedder.n_encoded,
            "cache_avoided_rate": cache_avoided_rate,
            "cache_file": str(cache_path),
            "cache_bytes": int(cache_bytes),
        },
        "targets": {
            "accuracy_target": config.CLASSIFIER_ACCURACY_TARGET,
            "diff_target": config.EVIDENCE_DIFF_TARGET,
            "accuracy_met": bool(accuracy_met),
            "diff_met": bool(diff_met),
        },
    }

    metrics_out = args.metrics_out or config.CLASSIFIER_METRICS_PATH
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)

    _write_confusion_csv(metrics.labels, metrics.confusion, config.CLASSIFIER_CONFUSION_CSV_PATH)
    png_written = False
    conf_png_written = False
    if not args.no_figure:
        png_written = _try_write_confusion_png(
            metrics.labels, metrics.confusion, config.CLASSIFIER_CONFUSION_PNG_PATH
        )
        conf_png_written, _ = _try_write_confidence_plots(
            confidence, config.CLASSIFIER_CONFIDENCE_HIST_PNG_PATH, config.CLASSIFIER_RELIABILITY_PNG_PATH
        )

    config.CLASSIFIER_REPORT_MD_PATH.write_text(_render_report_md(payload), encoding="utf-8")

    print()
    print("Classifier train/eval — Phase P3")
    print(f"  embedder             : {embedder.name}")
    print(f"  train / test         : {len(train_idx):,} / {len(test_idx):,} occurrences")
    print(f"  oracle agreement     : {metrics.accuracy:.4%}  "
          f"(occurrence-level; target >= {config.CLASSIFIER_ACCURACY_TARGET:.0%}: "
          f"{'PASS' if accuracy_met else 'FAIL'})")
    if diff is not None:
        print(f"  evidence label diff  : {diff['aspect_polarity_diff']:,} rows "
              f"({diff['aspect_polarity_diff_rate']:.4%})  "
              f"(target < {config.EVIDENCE_DIFF_TARGET:.0%}: {'PASS' if diff_met else 'FAIL'})")
        print(f"  full-label diff      : {diff['full_label_diff']:,} rows "
              f"({diff['full_label_diff_rate']:.4%})  [oracle-only subtype]")
    nlo, nhi = novel_summary["ci95"]
    print(f"  novel benchmark      : {novel_summary['accuracy']:.1%} full acc "
          f"(95% CI {nlo:.0%}-{nhi:.0%}, n={novel_summary['n']}); "
          f"aspect-only {novel_summary['aspect_accuracy']:.1%}, polarity {novel_summary['polarity_accuracy']:.1%}")
    occ_c, nov_c = confidence["occurrence_level"], confidence["novel_benchmark"]
    print(f"  confidence (occ)     : mean {occ_c['mean']:.3f} median {occ_c['median']:.3f} "
          f"ECE {occ_c['ece']:.3f}{' [degenerate: all correct]' if occ_c['degenerate'] else ''}")
    print(f"  confidence (novel)   : mean {nov_c['mean']:.3f} median {nov_c['median']:.3f} ECE {nov_c['ece']:.3f}")
    print(f"  training time        : {train_seconds:.2f}s | "
          f"inference {payload['benchmark']['inference_ms_per_sentence']:.4f} ms/sentence")
    print(f"  cache                : {embedder.n_encoded:,} unique encoded / {n_lookups:,} lookups "
          f"({payload['benchmark']['cache_avoided_rate']:.2%} served from cache)")
    print(f"  model artifact       : {model_path}")
    print(f"  metrics json         : {metrics_out}")
    print(f"  confusion csv        : {config.CLASSIFIER_CONFUSION_CSV_PATH}"
          + (f" | png: {config.CLASSIFIER_CONFUSION_PNG_PATH}" if png_written else " | png: (skipped)"))
    if conf_png_written:
        print(f"  confidence figures   : {config.CLASSIFIER_CONFIDENCE_HIST_PNG_PATH} | "
              f"{config.CLASSIFIER_RELIABILITY_PNG_PATH}")
    print(f"  report md            : {config.CLASSIFIER_REPORT_MD_PATH}")
    print()

    if not accuracy_met or not diff_met:
        logger.error("A Phase-P3 target was not met (accuracy_met=%s, diff_met=%s).",
                     accuracy_met, diff_met)
        return 1
    logger.info("Train/eval OK: accuracy %.4f, targets met.", metrics.accuracy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
