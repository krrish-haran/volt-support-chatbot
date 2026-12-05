"""Structured logging with mandatory masking on every handler."""
from __future__ import annotations

import json
import logging
import sys

from .masking import MaskingFilter


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }, ensure_ascii=False)


_configured = False


def setup_logging(level: str = "INFO", logfile: str | None = None) -> None:
    global _configured
    root = logging.getLogger("support")
    if _configured:
        root.setLevel(level)
        return
    root.setLevel(level)
    root.propagate = False
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if logfile:
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    for h in handlers:
        h.addFilter(MaskingFilter())
        h.setFormatter(JsonFormatter())
        root.addHandler(h)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"support.{name}")
    # filter on the logger too, so records reaching any handler (incl. pytest caplog) are masked
    if not any(isinstance(f, MaskingFilter) for f in logger.filters):
        logger.addFilter(MaskingFilter())
    return logger
