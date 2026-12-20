"""Logging setup.

- Console: human-readable single-line format.
- File: JSON lines, rotated daily, kept for keep_days days.
- Trace: each inbound message gets a trace id attached to every log along its pipeline.
- Secrets, full prompts, and raw chat text are never logged (only lengths and metadata)."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from zoneinfo import ZoneInfo

trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")

_STD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime", "trace"}


def new_trace() -> str:
    tid = uuid.uuid4().hex[:12]
    trace_id.set(tid)
    return tid


class _TraceFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.trace = trace_id.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        row = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "trace": getattr(record, "trace", "-"),
            "msg": record.getMessage(),
        }
        extra = {k: v for k, v in record.__dict__.items() if k not in _STD_ATTRS}
        if extra:
            row["extra"] = extra
        if record.exc_info:
            row["exc"] = self.formatException(record.exc_info)
        return json.dumps(row, ensure_ascii=False, default=str)


class _TzFormatter(logging.Formatter):
    """Format console timestamps in the configured timezone rather than the host system timezone."""

    def __init__(self, fmt: str, tz: ZoneInfo) -> None:
        super().__init__(fmt)
        self._tz = tz

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return datetime.fromtimestamp(record.created, self._tz).strftime("%H:%M:%S")


def setup_logging(log_dir: str | Path, level: str = "INFO", keep_days: int = 14, tz_name: str = "UTC",
                  console_level: str = "") -> None:
    """console_level filters screen output (useful during terminal chat) while file logs still record all levels."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    for h in list(root.handlers):
        root.removeHandler(h)
    flt = _TraceFilter()

    # Force UTF-8 on Windows so redirected output does not fall back to the legacy system encoding
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(_TzFormatter("%(asctime)s %(levelname)-7s [%(trace)s] %(name)s: %(message)s", ZoneInfo(tz_name)))
    console.addFilter(flt)
    if console_level:
        console.setLevel(console_level.upper())
    root.addHandler(console)

    d = Path(log_dir)
    d.mkdir(parents=True, exist_ok=True)
    fileh = TimedRotatingFileHandler(d / "aichar.jsonl", when="midnight", backupCount=keep_days, encoding="utf-8")
    fileh.setFormatter(JsonFormatter())
    fileh.addFilter(flt)
    root.addHandler(fileh)

    # Quiet noisy third-party loggers
    for noisy in ("httpx", "httpcore", "aiosqlite", "alembic.runtime.migration"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
