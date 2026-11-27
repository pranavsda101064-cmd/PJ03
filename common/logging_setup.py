"""Logging configuration helpers."""

import logging
import sys
from pathlib import Path

CONFIG: dict[str, object] = {
    "format": "%(asctime)s %(levelname)s %(name)s %(message)s",
    "datefmt": "%Y-%m-%d %H:%M:%S",
}

_CONFIGURED: bool = False


def _formatter() -> logging.Formatter:
    """Build the shared formatter."""
    return logging.Formatter(str(CONFIG["format"]), str(CONFIG["datefmt"]))


def configure_logging(level: str = "INFO", logfile: str | Path | None = None) -> None:
    """Configure the root logger once with console and optional file output."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = _formatter()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    if logfile is not None:
        path = Path(logfile)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return the logger registered under name."""
    return logging.getLogger(name)
