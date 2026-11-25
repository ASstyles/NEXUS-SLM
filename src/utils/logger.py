"""Structured JSON logging utility for NEXUS-SLM."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict

_EXTRA_KEYS = (
    "request_id",
    "model_version",
    "inference_mode",
    "category",
    "priority",
    "language",
    "requires_human",
    "latency_ms",
    "status",
    "endpoint",
)


class JsonLogFormatter(logging.Formatter):
    """Emit structured JSON log records suitable for production log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in _EXTRA_KEYS:
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "nexus_slm", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger using structured JSON formatting (or text when NEXUS_LOG_FORMAT=text)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        if os.getenv("NEXUS_LOG_FORMAT", "json").lower() == "text":
            formatter: logging.Formatter = logging.Formatter(
                fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        else:
            formatter = JsonLogFormatter()
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger
