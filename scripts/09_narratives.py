"""Stage 09 -- Narratives: recommendations + evidence appendix + evidence -> data/cache/narratives.json."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import narrative

logger = get_logger("prism.stage09")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build verified narrative cards for every profile's top-5 hotels.")
    parser.add_argument("--recommendations", type=Path, default=None,
                        help=f"Input recommendations JSON (default: {config.RECOMMENDATIONS_JSON_PATH}).")
    parser.add_argument("--appendix", type=Path, default=None,
                        help=f"Input evidence-appendix JSON (default: {config.EVIDENCE_APPENDIX_JSON_PATH}).")
    parser.add_argument("--profiles", type=Path, default=None,
                        help=f"Input parsed-profiles JSON (default: {config.PROFILES_PARSED_JSON_PATH}).")
    parser.add_argument("--evidence", type=Path, default=None,
                        help=f"Input evidence parquet (default: {config.EVIDENCE_PARQUET_PATH}).")
    parser.add_argument("--out", type=Path, default=None,
                        help=f"Output narratives JSON (default: {config.NARRATIVES_JSON_PATH}).")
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
        result = narrative.build_narratives(
            recommendations_path=args.recommendations,
            appendix_path=args.appendix,
            specs_path=args.profiles,
            evidence_path=args.evidence,
            out=args.out,
            write=not args.no_write,
            strict=not args.allow_invalid,
        )
    except FileNotFoundError as exc:
        logger.error("Narrative build failed: %s", exc)
        return 2
    except ValueError as exc:
        logger.error("Narrative build failed: %s", exc)
        return 2
    except narrative.NarrativeIntegrityError as exc:
        print()
        print(exc.report.summary())
        print()
        logger.error(
            "Narrative integrity check failed with %d error(s); nothing written. "
            "Re-run with --allow-invalid to persist for inspection.",
            len(exc.report.errors),
        )
        return 1

    print()
    print(result.report.summary())
    if result.narratives_path:
        print(f"  narratives written to: {result.narratives_path}")
    print()

    if not result.report.ok:
        logger.error("Narrative build completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Narrative build OK: %d cards.", result.report.n_cards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
