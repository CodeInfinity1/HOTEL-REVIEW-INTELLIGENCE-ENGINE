"""Stage 06 — Beliefs: reviews + weighted evidence -> beliefs/events/seasonality.parquet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import beliefs

logger = get_logger("prism.stage06")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the belief engine's three artifacts.")
    parser.add_argument("--reviews", type=Path, default=None,
                        help=f"Reviews parquet (default: {config.REVIEWS_PARQUET_PATH}).")
    parser.add_argument("--evidence", type=Path, default=None,
                        help=f"Weighted evidence parquet (default: {config.EVIDENCE_PARQUET_PATH}).")
    parser.add_argument("--beliefs-out", type=Path, default=None,
                        help=f"Output beliefs parquet (default: {config.BELIEFS_PARQUET_PATH}).")
    parser.add_argument("--events-out", type=Path, default=None,
                        help=f"Output events parquet (default: {config.EVENTS_PARQUET_PATH}).")
    parser.add_argument("--seasonality-out", type=Path, default=None,
                        help=f"Output seasonality parquet (default: {config.SEASONALITY_PARQUET_PATH}).")
    parser.add_argument("--no-write", action="store_true",
                        help="Validate only; do not write any artifact.")
    parser.add_argument("--allow-invalid", action="store_true",
                        help="Build (and write) even if integrity checks fail (for debugging).")
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)

    try:
        result = beliefs.build_beliefs(
            reviews_path=args.reviews,
            evidence_path=args.evidence,
            beliefs_out=args.beliefs_out,
            events_out=args.events_out,
            seasonality_out=args.seasonality_out,
            write=not args.no_write,
            strict=not args.allow_invalid,
        )
    except FileNotFoundError as exc:
        logger.error("Beliefs build failed: %s", exc)
        return 2
    except beliefs.BeliefsIntegrityError as exc:
        print()
        print(exc.report.summary())
        print()
        logger.error(
            "Beliefs integrity check failed with %d error(s); nothing written. "
            "Re-run with --allow-invalid to persist for inspection.",
            len(exc.report.errors),
        )
        return 1

    print()
    print(result.report.summary())
    if result.beliefs_path:
        print(f"  beliefs written to     : {result.beliefs_path}")
    if result.events_path:
        print(f"  events written to      : {result.events_path}")
    if result.seasonality_path:
        print(f"  seasonality written to : {result.seasonality_path}")
    print()

    if not result.report.ok:
        logger.error("Beliefs build completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Beliefs build OK: %d series.", result.report.n_series)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
