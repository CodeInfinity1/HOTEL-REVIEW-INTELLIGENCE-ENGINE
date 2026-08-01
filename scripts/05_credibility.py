"""Stage 05 — Credibility: reviews + evidence -> trust_flags.parquet + weighted evidence.parquet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import credibility

logger = get_logger("prism.stage05")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build per-hotel trust flags and weight evidence.")
    parser.add_argument("--reviews", type=Path, default=None,
                        help=f"Reviews parquet (default: {config.REVIEWS_PARQUET_PATH}).")
    parser.add_argument("--evidence", type=Path, default=None,
                        help=f"Input evidence parquet (default: {config.EVIDENCE_PARQUET_PATH}).")
    parser.add_argument("--trust-flags-out", type=Path, default=None,
                        help=f"Output trust-flags parquet (default: {config.TRUST_FLAGS_PARQUET_PATH}).")
    parser.add_argument("--evidence-out", type=Path, default=None,
                        help="Output evidence parquet (default: overwrite --evidence in place).")
    parser.add_argument("--no-write", action="store_true",
                        help="Validate only; do not write any artifact.")
    parser.add_argument("--allow-invalid", action="store_true",
                        help="Build (and write) even if integrity checks fail (for debugging).")
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)

    evidence_out = args.evidence_out or args.evidence

    try:
        result = credibility.build_credibility(
            reviews_path=args.reviews,
            evidence_path=args.evidence,
            trust_flags_out=args.trust_flags_out,
            evidence_out=evidence_out,
            write=not args.no_write,
            strict=not args.allow_invalid,
        )
    except FileNotFoundError as exc:
        logger.error("Credibility build failed: %s", exc)
        return 2
    except credibility.CredibilityIntegrityError as exc:
        print()
        print(exc.report.summary())
        print()
        logger.error(
            "Trust-flags integrity check failed with %d error(s); nothing written. "
            "Re-run with --allow-invalid to persist for inspection.",
            len(exc.report.errors),
        )
        return 1

    print()
    print(result.report.summary())
    if result.trust_flags_path:
        print(f"  trust flags written to : {result.trust_flags_path}")
    if result.evidence_path:
        print(f"  evidence written to     : {result.evidence_path}")
    print()

    if not result.report.ok:
        logger.error("Credibility build completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Credibility build OK: %d hotels.", result.report.n_hotels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
