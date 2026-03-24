# src/utils/logger.py
"""Project-wide logger using loguru."""

import sys
from pathlib import Path
from loguru import logger


def setup_logger(log_file: str | Path | None = None, level: str = "INFO") -> None:
    """Configure loguru for console + optional file output."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
        colorize=True,
    )
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_file,
            level=level,
            rotation="10 MB",
            retention="7 days",
            encoding="utf-8",
        )


# Call once at import so every module that does `from src.utils.logger import logger`
# gets a sensibly configured logger.
setup_logger()

__all__ = ["logger", "setup_logger"]
