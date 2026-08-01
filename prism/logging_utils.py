"""Uniform logging for all PRISM modules and CLI scripts."""
from __future__ import annotations

import logging
from typing import Union

from prism import config

_configured: bool = False


def configure_logging(level: Union[str, int] = config.DEFAULT_LOG_LEVEL) -> None:
    """Configure the root logger once. Subsequent calls only adjust the level."""
    global _configured
    resolved = _resolve_level(level)
    if not _configured:
        logging.basicConfig(
            level=resolved,
            format=config.LOG_FORMAT,
            datefmt=config.LOG_DATEFMT,
        )
        _configured = True
    else:
        logging.getLogger().setLevel(resolved)


def _resolve_level(level: Union[str, int]) -> int:
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).upper())
    if isinstance(resolved, int):
        return resolved
    return logging.INFO


def get_logger(name: str) -> logging.Logger:
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
