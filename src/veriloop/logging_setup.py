"""Structured JSON logging with file rotation and optional Logstash HTTP shipping."""

from __future__ import annotations

import collections
import json
import logging
import logging.handlers
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import structlog

from veriloop.config import Settings

# Thread-safe ring buffer so the live demo UI can inspect recent structured events directly.
_RECENT_LOGS: collections.deque[dict[str, Any]] = collections.deque(maxlen=400)
_RECENT_LOCK = threading.Lock()
_CONFIGURED = False


class RingBufferHandler(logging.Handler):
    """Captures formatted JSON log records into an in-memory ring buffer."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            raw = self.format(record)
            parsed = json.loads(raw)
        except Exception:
            parsed = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname.lower(),
                "logger": record.name,
                "event": record.getMessage(),
            }
        with _RECENT_LOCK:
            _RECENT_LOGS.appendleft(parsed)


class LogstashHttpHandler(logging.Handler):
    """Non-blocking background shipper sending structured logs to Logstash HTTP input."""

    def __init__(self, endpoint_url: str) -> None:
        super().__init__()
        self.endpoint_url = endpoint_url
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2000)
        self._thread = threading.Thread(target=self._worker, daemon=True, name="logstash-shipper")
        self._thread.start()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            raw = self.format(record)
            payload = json.loads(raw)
        except Exception:
            payload = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname.lower(),
                "logger": record.name,
                "event": record.getMessage(),
            }
        payload.setdefault("service", "veriloop-api")
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            pass

    def _worker(self) -> None:
        with httpx.Client(timeout=3.0) as client:
            while True:
                item = self._queue.get()
                try:
                    client.post(self.endpoint_url, json=item)
                except Exception:
                    # Never crash application execution if ELK profile is stopped.
                    pass
                finally:
                    self._queue.task_done()


def configure_logging(settings: Settings, force: bool = False) -> None:
    """Configure structlog + stdlib logging across stdout, JSONL file, ring buffer, and Logstash."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    log_path = Path(settings.log_file_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.log_format.lower() == "console":
        console_renderer: Any = structlog.dev.ConsoleRenderer(colors=False)
    else:
        console_renderer = structlog.processors.JSONRenderer()

    json_formatter = structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(),
        foreign_pre_chain=shared_processors,
    )
    stdout_formatter = structlog.stdlib.ProcessorFormatter(
        processor=console_renderer,
        foreign_pre_chain=shared_processors,
    )

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)

    stdout_handler = logging.StreamHandler()
    stdout_handler.setFormatter(stdout_formatter)
    root_logger.addHandler(stdout_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(json_formatter)
    root_logger.addHandler(file_handler)

    ring_handler = RingBufferHandler()
    ring_handler.setFormatter(json_formatter)
    root_logger.addHandler(ring_handler)

    if settings.logstash_http_url:
        logstash_handler = LogstashHttpHandler(settings.logstash_http_url)
        logstash_handler.setFormatter(json_formatter)
        root_logger.addHandler(logstash_handler)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Keep noisy HTTP client debug logs calm.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


def get_recent_logs(
    limit: int = 100,
    level: str | None = None,
    trace_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return most recent structured log entries from the ring buffer."""
    with _RECENT_LOCK:
        items = list(_RECENT_LOGS)
    filtered: list[dict[str, Any]] = []
    target_level = level.lower() if level else None
    for entry in items:
        if target_level and str(entry.get("level", "")).lower() != target_level:
            continue
        if trace_id and entry.get("trace_id") != trace_id:
            continue
        filtered.append(entry)
        if len(filtered) >= limit:
            break
    return filtered
