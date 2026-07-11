"""Uniform logging for all PRISM modules and CLI scripts.

Call :func:`get_logger` from any module. The root handler is configured once,
lazily, on first use so importing the library never mutates global logging
state unexpectedly, while scripts still get readable console output.
"""
from __future__ import annotations

import logging
from typing import Union

from prism import config

_configured: bool = False


def configure_logging(level: Union[str, int] = config.DEFAULT_LOG_LEVEL) -> None:
    """Configure the root logger once. Subsequent calls only adjust the level.

    Parameters
    ----------
    level:
        A logging level name (e.g. ``"INFO"``) or numeric level.
    """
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
    """Translate a level name or number into a numeric logging level."""
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).upper())
    if isinstance(resolved, int):
        return resolved
    return logging.INFO


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, ensuring logging has been configured."""
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
