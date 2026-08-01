"""Stage 02 — Forensics: reads reviews.parquet + the oracle, validates oracle coverage
and rating consistency, and writes an audit report to evaluation/reports/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import data_io, forensics

logger = get_logger("prism.stage02")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Forensic decode + rating-consistency audit.")
    parser.add_argument("--reviews", type=Path, default=None,
                        help=f"Reviews parquet (default: {config.REVIEWS_PARQUET_PATH}).")
    parser.add_argument("--oracle", type=Path, default=None,
                        help=f"Oracle CSV (default: {config.ORACLE_MAP_PATH}).")
    parser.add_argument("--report-md", type=Path, default=None,
                        help=f"Markdown audit output (default: {config.FORENSICS_AUDIT_MD_PATH}).")
    parser.add_argument("--report-json", type=Path, default=None,
                        help=f"JSON audit output (default: {config.FORENSICS_AUDIT_JSON_PATH}).")
    parser.add_argument("--emit-inventory", action="store_true",
                        help=f"Also write the sentence inventory to {config.SENTENCE_INVENTORY_PATH}.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Do not fail if coverage is below 100%% (for exploratory runs).")
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)
    config.ensure_directories()

    try:
        reviews = data_io.load_reviews(args.reviews)
        oracle = forensics.load_oracle(args.oracle)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Forensics setup failed: %s", exc)
        return 2

    coverage = forensics.validate_oracle_coverage(reviews, oracle)
    audit = forensics.compute_rating_consistency(reviews, oracle)

    report_md = args.report_md or config.FORENSICS_AUDIT_MD_PATH
    report_json = args.report_json or config.FORENSICS_AUDIT_JSON_PATH
    report_md.parent.mkdir(parents=True, exist_ok=True)

    report_md.write_text(
        forensics.render_audit_markdown(coverage, audit, oracle), encoding="utf-8"
    )
    with report_json.open("w", encoding="utf-8") as handle:
        json.dump(forensics.audit_to_dict(coverage, audit, oracle), handle, indent=2)

    if args.emit_inventory:
        inventory = forensics.build_sentence_inventory(reviews, oracle)
        config.SENTENCE_INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        inventory.to_csv(config.SENTENCE_INVENTORY_PATH, index=False)
        logger.info("Wrote sentence inventory to %s", config.SENTENCE_INVENTORY_PATH)

    print()
    print(coverage.summary())
    print()
    print(audit.summary())
    print()
    print(f"  audit (markdown) : {report_md}")
    print(f"  audit (json)     : {report_json}")
    print()

    status = 0
    if not coverage.fully_covered and not args.allow_partial:
        logger.error(
            "Coverage incomplete: %d unmatched unique sentence(s).",
            len(coverage.unmatched),
        )
        status = 1
    if not audit.deterministic:
        logger.error("Rating audit found %d contradiction(s).", audit.n_contradictions)
        status = 1
    if status == 0:
        logger.info("Forensics OK: 100% coverage, deterministic rating mapping.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
