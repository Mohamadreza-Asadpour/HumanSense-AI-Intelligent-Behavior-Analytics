"""Structured logging for HumanSense AI.

Provides a plain-text console formatter, an optional JSON formatter for
production deployments and an optional rotating file handler. Configuration
comes exclusively from :class:`app.core.config.LoggingConfig`.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_LOGGER_NAME = "humansense"
_RESERVED_LOGRECORD_KEYS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
        "asctime",
    }
)


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects.

    Extra attributes passed via ``logger.info("msg", extra={"track_id": 3})``
    are merged into the object, giving structured, queryable logs.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOGRECORD_KEYS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def build_console_formatter(json_logs: bool) -> logging.Formatter:
    if json_logs:
        return JsonFormatter()
    return logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_logging(
    *,
    level: str = "INFO",
    json_logs: bool = False,
    log_dir: str | Path = "logs",
    rotating_file: bool = True,
    max_bytes: int = 5_242_880,
    backup_count: int = 5,
) -> logging.Logger:
    """Configure the ``humansense`` logger tree.

    Safe to call multiple times: existing handlers are replaced, not
    duplicated.
    """
    root = logging.getLogger(_LOGGER_NAME)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(_console_handler(json_logs))
    if rotating_file:
        file_handler = _rotating_file_handler(Path(log_dir), max_bytes, backup_count)
        if file_handler is not None:
            file_handler.setFormatter(build_console_formatter(json_logs))
            root.addHandler(file_handler)
    root.propagate = False
    return root


def _console_handler(json_logs: bool) -> logging.Handler:
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(build_console_formatter(json_logs))
    return handler


def _rotating_file_handler(log_dir: Path, max_bytes: int, backup_count: int) -> logging.Handler | None:
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        from logging.handlers import RotatingFileHandler

        handler = RotatingFileHandler(
            log_dir / "humansense.log",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        return handler
    except OSError:  # pragma: no cover - filesystem-dependent
        logging.getLogger(_LOGGER_NAME).warning(
            "Could not create log directory %s; file logging disabled", log_dir
        )
        return None


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger, e.g. ``humansense.detection``."""
    if name == _LOGGER_NAME or name.startswith(f"{_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")
