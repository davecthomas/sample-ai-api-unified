"""Capture ai-api-unified observability events for the live log pane.

The library's observability middleware emits metadata-only events through
standard Python loggers. A buffering handler on those loggers feeds two views:
the text lines in each screen's observability pane, and the event records
(name plus fields) the Observability screen filters and totals. Optionally,
file handlers mirror the events (and the library's own logs) to datestamped
files under ./logs: a text log for reading, and a JSON-lines file with one
event per line, which the Observability screen reads for earlier sessions and
``jq`` can filter by any field.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import deque
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

OBSERVABILITY_LOGGERS = (
    "ai_api_unified.middleware.observability",
    "ai_api_unified.middleware.metrics",
    # Financial-ops cost topic (library 2.10.0): ai_api_call_cost events land
    # here when the profile's emit_cost is on.
    "ai_api_unified.observability.cost",
)

#: This app's own logger: every failed call (``errors.report``) and warning.
APP_LOGGER = "sample_ai_api_unified"

# Loggers the log file also records, beyond the observability loggers: the
# library itself and the Google SDK, for a failure's context, and this app.
_FILE_LOGGERS = OBSERVABILITY_LOGGERS + ("ai_api_unified", "google_genai", APP_LOGGER)

_BUFFER: deque[str] = deque(maxlen=500)
# Event records for the Observability screen: this session's events, newest last.
_RECORDS: deque[dict[str, Any]] = deque(maxlen=5000)
_installed = False
_file_handler: logging.Handler | None = None
_jsonl_handler: logging.Handler | None = None
_total_emitted = 0  # monotonic; unlike len(_BUFFER), unaffected by deque eviction
_records_emitted = 0

JSONL_PREFIX = "events-"


def event_record(record: logging.LogRecord) -> dict[str, Any] | None:
    """The event as one flat dict, or None for a plain log line.

    Library events log with ``record.args == (event_name, fields)`` whether or
    not structured fields are on, so the fields are read from there, never
    parsed out of the message.
    """
    args = record.args
    if not (
        isinstance(args, tuple)
        and len(args) == 2
        and isinstance(args[0], str)
        and isinstance(args[1], Mapping)
    ):
        return None
    logged_at = datetime.fromtimestamp(record.created).astimezone().isoformat()
    return {**dict(args[1]), "logged_at": logged_at, "event_name": args[0], "logger": record.name}


class _BufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        global _total_emitted, _records_emitted
        timestamp = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        _BUFFER.append(f"[{timestamp}] {record.levelname} {record.getMessage()}")
        _total_emitted += 1
        event = event_record(record)
        if event is not None:
            _RECORDS.append(event)
            _records_emitted += 1


class _JsonlHandler(logging.Handler):
    """Appends each event to ``events-<date>.jsonl``, one JSON object per line."""

    def __init__(self, directory: Path) -> None:
        super().__init__(level=logging.DEBUG)
        self._directory = directory
        self._write_lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        event = event_record(record)
        if event is None:
            return
        try:
            # default=str keeps Decimal costs exact and turns other values to text.
            line = json.dumps(event, default=str)
            path = self._directory / f"{JSONL_PREFIX}{date.today().isoformat()}.jsonl"
            with self._write_lock, path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:  # noqa: BLE001 - logging must never fail a call
            self.handleError(record)


def install() -> None:
    global _installed
    if _installed:
        return
    handler = _BufferHandler()
    for name in OBSERVABILITY_LOGGERS:
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)
        # Events render in the app's own panes; don't also spray raw log lines
        # over the menus (SAMPLE_APP_RAW_LOGS=1 restores them for debugging).
        logger.propagate = os.environ.get("SAMPLE_APP_RAW_LOGS", "") == "1"
    for noisy in ("httpx", "google_genai", "presidio-analyzer", "ai_api_unified"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # The app's log lines go to the log file only, never over the TUI. The
    # NullHandler stops Python printing warnings to stderr when no file is set.
    app_logger = logging.getLogger(APP_LOGGER)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = os.environ.get("SAMPLE_APP_RAW_LOGS", "") == "1"
    app_logger.addHandler(logging.NullHandler())
    _installed = True


def enable_file_logging(log_dir: Path | None = None) -> Path:
    """Mirror observability events and library logs to a datestamped log file.

    Kept separate from ``install`` so tests can capture events in the buffer
    without creating files. Idempotent: repeated calls reuse the one handler.
    Returns the path of the active log file.
    """
    global _file_handler
    from . import paths

    directory = log_dir if log_dir is not None else paths.LOGS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"observability-{datetime.now().strftime('%Y-%m-%d')}.log"

    if _file_handler is not None:
        return log_path

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    for name in _FILE_LOGGERS:
        logger = logging.getLogger(name)
        # Lower the level so the file captures the library's INFO/ERROR context
        # (e.g. a failed video download), not just warnings.
        if logger.level == logging.NOTSET or logger.level > logging.INFO:
            logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    _file_handler = handler
    enable_jsonl_logging(directory)
    # Record where logs go, in both the live pane (buffer) and the file itself.
    logging.getLogger(OBSERVABILITY_LOGGERS[0]).info("File logging enabled -> %s", log_path)
    return log_path


def enable_jsonl_logging(log_dir: Path | None = None) -> Path:
    """Write every event to ``events-<date>.jsonl`` in ``log_dir``. Idempotent."""
    global _jsonl_handler
    from . import paths

    directory = log_dir if log_dir is not None else paths.LOGS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    if _jsonl_handler is None:
        _jsonl_handler = _JsonlHandler(directory)
        for name in OBSERVABILITY_LOGGERS:
            logging.getLogger(name).addHandler(_jsonl_handler)
    return jsonl_path(directory)


def jsonl_path(log_dir: Path | None = None, day: date | None = None) -> Path:
    from . import paths

    directory = log_dir if log_dir is not None else paths.LOGS_DIR
    return directory / f"{JSONL_PREFIX}{(day or date.today()).isoformat()}.jsonl"


def records() -> list[dict[str, Any]]:
    """This session's event records, oldest first."""
    return list(_RECORDS)


def record_count() -> int:
    """Event records ever captured this session (not capped by the buffer)."""
    return _records_emitted


def saved_records(days: int | None, log_dir: Path | None = None) -> list[dict[str, Any]]:
    """Event records from the JSON-lines files, oldest first.

    ``days`` counts back from today: 1 is today only, None is every file.
    A line that does not parse is skipped.
    """
    from . import paths

    directory = log_dir if log_dir is not None else paths.LOGS_DIR
    if not directory.is_dir():
        return []
    oldest = date.today() - timedelta(days=days - 1) if days else None
    found: list[dict[str, Any]] = []
    for path in sorted(directory.glob(f"{JSONL_PREFIX}*.jsonl")):
        try:
            day = date.fromisoformat(path.stem[len(JSONL_PREFIX) :])
        except ValueError:
            continue
        if oldest is not None and day < oldest:
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    found.append(event)
    return found


def clear() -> None:
    _BUFFER.clear()
    _RECORDS.clear()


def tail(count: int = 12) -> list[str]:
    return list(_BUFFER)[-count:]


def all_events() -> list[str]:
    return list(_BUFFER)


def event_count() -> int:
    """Total events ever emitted (not capped by the buffer size)."""
    return _total_emitted


def events_since(count: int) -> list[str]:
    """Events emitted after the point where event_count() returned ``count``."""
    new = _total_emitted - count
    if new <= 0:
        return []
    return list(_BUFFER)[-min(new, len(_BUFFER)) :]
