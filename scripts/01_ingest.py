#!/usr/bin/env python3
"""Stage 01 — Ingest: raw JSON -> normalized reviews.parquet + profiles passthrough.

Usage:
    python scripts/01_ingest.py [--raw-dir DIR] [--reviews-out PATH]
                                [--profiles-out PATH] [--no-write]
                                [--log-level LEVEL]

Exit codes:
    0  success (no error-severity validation issues)
    1  validation failed (error-severity issues present)
    2  input/IO error (missing or malformed raw files)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config  # noqa: E402
from prism.logging_utils import configure_logging, get_logger  # noqa: E402
from prism import data_io  # noqa: E402

logger = get_logger("prism.stage01")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest and normalize the hotel-review corpus.")
    parser.add_argument(
        "--raw-dir", type=Path, default=None,
        help=f"Directory holding the raw JSON files (default: {config.RAW_DIR}).",
    )
    parser.add_argument("--reviews-out", type=Path, default=None,
                        help=f"Output parquet path (default: {config.REVIEWS_PARQUET_PATH}).")
    parser.add_argument("--profiles-out", type=Path, default=None,
                        help=f"Output profiles JSON path (default: {config.PROFILES_PASSTHROUGH_PATH}).")
    parser.add_argument("--no-write", action="store_true",
                        help="Validate only; do not write artifacts.")
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)

    raw_reviews_path = (args.raw_dir / config.RAW_REVIEWS_FILENAME) if args.raw_dir else None
    raw_profiles_path = (args.raw_dir / config.RAW_PROFILES_FILENAME) if args.raw_dir else None

    try:
        result = data_io.ingest(
            raw_reviews_path=raw_reviews_path,
            raw_profiles_path=raw_profiles_path,
            reviews_out=args.reviews_out,
            profiles_out=args.profiles_out,
            write=not args.no_write,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Ingest failed: %s", exc)
        return 2

    print()
    print(result.report.summary())
    print(f"  profiles             : {result.n_profiles}")
    if result.reviews_path:
        print(f"  reviews written to   : {result.reviews_path}")
        print(f"  profiles written to  : {result.profiles_path}")
    print()

    if not result.report.ok:
        logger.error("Ingest completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Ingest OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
