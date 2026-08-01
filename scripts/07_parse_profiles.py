"""Stage 07 — Profiles: raw user_profiles.json -> profiles_parsed.json."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config
from prism.logging_utils import configure_logging, get_logger
from prism import profiles

logger = get_logger("prism.stage07")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse raw profiles into structured PreferenceSpecs.")
    parser.add_argument("--profiles", type=Path, default=None,
                        help=f"Raw profiles JSON (default: {config.RAW_PROFILES_PATH}).")
    parser.add_argument("--output", type=Path, default=None,
                        help=f"Output parsed-profiles JSON (default: {config.PROFILES_PARSED_JSON_PATH}).")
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
        result = profiles.build_profiles(
            records_path=args.profiles,
            output_path=args.output,
            write=not args.no_write,
            strict=not args.allow_invalid,
        )
    except FileNotFoundError as exc:
        logger.error("Profiles build failed: %s", exc)
        return 2
    except profiles.ProfilesIntegrityError as exc:
        print()
        print(exc.report.summary())
        print()
        logger.error(
            "Profiles integrity check failed with %d error(s); nothing written. "
            "Re-run with --allow-invalid to persist for inspection.",
            len(exc.report.errors),
        )
        return 1

    print()
    print(result.report.summary())
    if result.output_path:
        print(f"  parsed profiles written to : {result.output_path}")
    print()

    if not result.report.ok:
        logger.error("Profiles build completed with %d error(s).", len(result.report.errors))
        return 1
    logger.info("Profiles build OK: %d profiles.", result.report.n_profiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
