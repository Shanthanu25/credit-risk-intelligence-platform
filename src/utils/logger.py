"""Centralised logging setup using loguru."""

import sys
import os
from loguru import logger

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Remove default handler and re-add with clean format
logger.remove()
logger.add(
    sys.stderr,
    level=LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
           "<level>{level: <8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
           "<level>{message}</level>",
    colorize=True,
)

# Also log to file inside container
logger.add(
    "/tmp/credit_risk.log",
    level="DEBUG",
    rotation="10 MB",
    retention="7 days",
    compression="zip",
)


def get_logger(name: str):
    """Return a child logger bound to a module name."""
    return logger.bind(module=name)