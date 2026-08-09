"""Structured logging configuration for GameVision.

Uses ``loguru`` when available for nicer formatting, and transparently
falls back to the Python standard-library ``logging`` module otherwise so
the package never hard-fails on a missing optional dependency.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

_CONFIGURED = False


class _StdLoggerAdapter:
    """Thin wrapper so call sites can use ``logger.info(...)`` regardless of backend."""

    def __init__(self, name: str = "gamevision") -> None:
        self._logger = logging.getLogger(name)

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.error(msg, *args, **kwargs)

    def exception(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.exception(msg, *args, **kwargs)


def configure_logging(level: str = "INFO", log_file: str | None = None) -> _StdLoggerAdapter:
    """Configure and return the GameVision logger.

    Idempotent: repeated calls will not duplicate handlers.
    """
    global _CONFIGURED

    logger = logging.getLogger("gamevision")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not _CONFIGURED:
        formatter = logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(message)s",
            datefmt="%H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        logger.propagate = False
        _CONFIGURED = True

    return _StdLoggerAdapter("gamevision")


def get_logger() -> _StdLoggerAdapter:
    """Return the GameVision logger, configuring defaults if necessary."""
    if not _CONFIGURED:
        return configure_logging()
    return _StdLoggerAdapter("gamevision")
