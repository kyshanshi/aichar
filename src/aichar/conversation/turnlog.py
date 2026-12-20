"""Per-turn reply trace log.

Plain app logs don't show what the model thought or which check altered a line when a reply goes wrong. Each turn records a full trace: incoming messages, prompt context, think-first pass output, first draft,
each check's feedback/edits, and the final sent text.

- Stored under config.turn_log_dir (e.g. data/eval/turns/) as one daily .jsonl file; retained for turn_log_days days with automatic cleanup.
- Logging errors only emit a single log line and never affect replies.
- Usage: call begin() at the start of ConversationService._reply and finish() at the end; anywhere in between (including concurrent subtasks), call
  note(stage, ...) / put(key, value) to record data on the active turn propagated via contextvars."""
from __future__ import annotations

import json
import logging
from contextvars import ContextVar, Token
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

_current: ContextVar[dict | None] = ContextVar("turn_record", default=None)
TEXT_MAX = 8000  # Max characters stored per text field (prompt context blocks can be large)


def _cut(v):
    return v[:TEXT_MAX] if isinstance(v, str) else v


def put(key: str, value) -> None:
    """Store a key-value pair on the current turn trace (no-op if no turn is active)."""
    rec = _current.get()
    if rec is not None:
        rec[key] = _cut(value)


def note(stage: str, **data) -> None:
    """Record a pipeline step: which check ran, what it saw, and what it changed."""
    rec = _current.get()
    if rec is not None:
        rec["steps"].append({"stage": stage, **{k: _cut(v) for k, v in data.items()}})


def changed(stage: str, before: str, after: str, **data) -> None:
    """Record a step only if the reply text changed before and after a check."""
    if before != after:
        note(stage, before=before, after=after, **data)


class TurnLog:
    def __init__(self, folder: str, keep_days: int = 7) -> None:
        self._dir = Path(folder) if folder else None
        self._keep = keep_days
        self._pruned_for = ""

    @property
    def enabled(self) -> bool:
        return self._dir is not None

    def begin(self, now: datetime, **fields) -> Token | None:
        if self._dir is None:
            return None
        rec = {"ts": now.isoformat(timespec="seconds"), **{k: _cut(v) for k, v in fields.items()}, "steps": []}
        return _current.set(rec)

    def finish(self, token: Token | None, outcome: str) -> None:
        if token is None:
            return
        rec = _current.get()
        _current.reset(token)
        if rec is None or self._dir is None:
            return
        rec["outcome"] = outcome
        try:
            day = rec["ts"][:10]
            self._dir.mkdir(parents=True, exist_ok=True)
            with open(self._dir / f"{day}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if day != self._pruned_for:
                self._prune(day)
        except Exception:
            log.exception("Failed to write turn log (reply unaffected)")

    def _prune(self, today: str) -> None:
        self._pruned_for = today
        cut = (datetime.fromisoformat(today) - timedelta(days=self._keep - 1)).strftime("%Y-%m-%d")
        for p in self._dir.glob("*.jsonl"):
            if p.stem < cut:
                p.unlink(missing_ok=True)
