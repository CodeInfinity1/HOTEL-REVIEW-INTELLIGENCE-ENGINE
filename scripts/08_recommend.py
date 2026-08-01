"""Stage 08 — Decision: profiles + beliefs -> recommendations.json + evidence_appendix.json."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import decision

logger = get_logger("prism.stage08")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build schema-exact recommendations + evidence appendix.")
    parser.add_argument("--travel-month", default=config.DECISION_TRAVEL_MONTH_NOW,
                        help=(f"'{config.DECISION_TRAVEL_MONTH_NOW}' (grid end) or an explicit YYYY-MM "
                              f"within {config.BELIEF_GRID_START}..{config.BELIEF_GRID_END}."))
    parser.add_argument("--recommendations-out", type=Path, default=None,
                        help=f"Output recommendations JSON (default: {config.RECOMMENDATIONS_JSON_PATH}).")
    parser.add_argument("--appendix-out", type=Path, default=None,
                        help=f"Output evidence-appendix JSON (default: {config.EVIDENCE_APPENDIX_JSON_PATH}).")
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
        result = decision.build_decisions(
            travel_month=args.travel_month,
            recommendations_out=args.recommendations_out,
            appendix_out=args.appendix_out,
            write=not args.no_write,
            strict=not args.allow_invalid,
        )
    except FileNotFoundError as exc:
        logger.error("Decision build failed: %s", exc)
        return 2
    except ValueError as exc:
        logger.error("Decision build failed: %s", exc)
        return 2
    except decision.DecisionIntegrityError as exc:
        print()
        print(exc.report.summary())
        print()
        logger.error(
            "Decision integrity check failed with %d error(s); nothing written. "
            "Re-run with --allow-invalid to persist for inspection.",
            len(exc.report.errors),
        )
        return 1

    print()
    print(result.report.summary())
    if result.recommendations_path:
        print(f"  recommendations written to : {result.recommendations_path}")
    if result.appendix_path:
        print(f"  evidence appendix written to: {result.appendix_path}")
    print()

    if not result.report.ok:
        logger.error("Decision build completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Decision build OK: %d profiles.", result.report.n_profiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
