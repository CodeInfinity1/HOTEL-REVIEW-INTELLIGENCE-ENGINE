"""Stage 03 — Extract: reviews.parquet + a backend -> canonical evidence.parquet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import evidence

logger = get_logger("prism.stage03")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the canonical evidence store.")
    parser.add_argument(
        "--backend", choices=list(config.VALID_SOURCES), default=config.SOURCE_ORACLE,
        help=f"Extraction backend (default: {config.SOURCE_ORACLE}).",
    )
    parser.add_argument("--reviews", type=Path, default=None,
                        help=f"Reviews parquet (default: {config.REVIEWS_PARQUET_PATH}).")
    parser.add_argument("--evidence-out", type=Path, default=None,
                        help=f"Output evidence parquet (default: {config.EVIDENCE_PARQUET_PATH}).")
    parser.add_argument("--no-write", action="store_true",
                        help="Validate only; do not write the evidence artifact.")
    parser.add_argument("--allow-invalid", action="store_true",
                        help="Build (and write) even if integrity checks fail (for debugging).")
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)

    try:
        backend = evidence.make_backend(args.backend)
    except (FileNotFoundError, ValueError, NotImplementedError) as exc:
        logger.error("Backend setup failed: %s", exc)
        return 2

    try:
        result = evidence.build_evidence(
            backend,
            reviews_path=args.reviews,
            evidence_out=args.evidence_out,
            write=not args.no_write,
            strict=not args.allow_invalid,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Extract failed: %s", exc)
        return 2
    except evidence.EvidenceIntegrityError as exc:
        print()
        print(exc.report.summary())
        print()
        logger.error(
            "Evidence integrity check failed with %d error(s); nothing written. "
            "Re-run with --allow-invalid to persist for inspection.",
            len(exc.report.errors),
        )
        return 1

    print()
    print(result.report.summary())
    print(f"  backend              : {result.backend}")
    if result.evidence_path:
        print(f"  evidence written to  : {result.evidence_path}")
    print()

    if not result.report.ok:
        logger.error("Extract completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Extract OK: %d evidence rows.", result.report.n_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
