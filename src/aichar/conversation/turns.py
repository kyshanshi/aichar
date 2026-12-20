"""Persist inbound messages immediately and consume serially per chat; consecutive messages from the same sender form one turn.

Pending items are stored in the state table and survive shutdown; on restart, only non-expired items that still have permission are recovered.
Never holds DB locks across model calls or timers. Transport delivery and local persistence are not transactional, so crash-safe exactly-once is not guaranteed."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Awaitable, Callable

from aichar.core.clock import Clock
from aichar.core.config import ConversationConfig
from aichar.core.events import ChatRef, InboundMessage, Segment
from aichar.storage.repos import MessageRepo, StateRepo

log = logging.getLogger(__name__)
PREFIX = "conversation.pending:"


@dataclass(frozen=True)
class Entry:
    msg: InboundMessage
    stored_id: int
    mode: str
    received_at: float


class TurnBuffer:
    def __init__(self, messages: MessageRepo, state: StateRepo | None, clock: Clock,
                 config: ConversationConfig, process: Callable[[list[Entry]], Awaitable[list[Entry]]],
                 mode_for: Callable[[InboundMessage], str],
                 after: Callable[[ChatRef], Awaitable[None]]):
        self.messages, self.state, self.clock, self.config = messages, state, clock, config
        self.process, self.mode_for = process, mode_for
        self.after = after
        self.pending: dict[str, list[Entry]] = defaultdict(list)
        self.locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.changed: dict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.workers: dict[str, asyncio.Task] = {}
        self.due: dict[str, float] = {}
        self.closed = False
        # Covers load/persist only; never held across model calls or sleeps
        self._lifecycle = asyncio.Lock()
        self._loaded: set[str] = set()
        self._close_task: asyncio.Task | None = None

    @staticmethod
    async def _finish_transaction(task: asyncio.Task) -> tuple[object, bool]:
        """Shield commit from repeated cancellations; the caller re-raises cancellation after getting a definitive outcome."""
        cancelled = False
        while True:
            try:
                return await asyncio.shield(task), cancelled
            except asyncio.CancelledError:
                if task.done():
                    return task.result(), True
                cancelled = True

    async def receive(self, msg: InboundMessage, mode: str) -> None:
        if self.closed or mode == "ignore":
            return
        key = msg.chat.key
        cancelled = False
        worker = None
        t0 = time.monotonic()
        async with self._lifecycle, self.locks[key]:
            if self.closed:
                return
            # Online recovery callback may fire after the first new inbound message; load the old queue first to avoid overwriting it with an empty snapshot
            await self._load(key)
            if await self.messages.exists(msg.chat, msg.platform_msg_id):
                if self.pending[key]:
                    self._start(key)
                return
            now = self.clock.utcnow()
            received_at = now.timestamp()
            if self.state is not None:
                write = self.messages.add_inbound_pending(
                    msg, state_key=PREFIX + key, previous_rows=self._rows(key),
                    due=self.due.get(key), received_at=received_at, now=now,
                )
            else:
                write = self.messages.add(
                    msg.chat, role="user", sender_id=msg.sender_id, sender_name=msg.sender_name,
                    text=msg.text, segments=msg.segments, platform_msg_id=msg.platform_msg_id, created_at=msg.sent_at,
                )
            # SQLite commit and task cancellation can race; obtain a definitive transaction outcome before syncing memory
            # Avoid leaving a committed DB item missing from memory if the caller cancels
            transaction = asyncio.create_task(write)
            row_id, cancelled = await self._finish_transaction(transaction)
            self.pending[key].append(Entry(msg, row_id, mode, received_at))
            self.changed[key].set()
            # Log enqueue latency and queue depth to diagnose missed follow-up messages
            log.info("Enqueued chat=%s queued=%d elapsed=%.0fms", key, len(self.pending[key]),
                     (time.monotonic() - t0) * 1000)
            if not self.closed:
                self._start(key)
                worker = self.workers.get(key)
        if cancelled:
            raise asyncio.CancelledError
        if worker is None:
            return
        # Preserve EventBus.publish completion semantics; cancelling one caller does not cancel the whole chat worker
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            if not self.closed:
                raise

    def _start(self, key: str) -> None:
        if self.closed or not self.pending[key]:
            return
        if key not in self.workers or self.workers[key].done():
            self.workers[key] = asyncio.create_task(self._run(key))
            self.workers[key].add_done_callback(self._observe)

    @staticmethod
    def _observe(task: asyncio.Task) -> None:
        # Recovered workers have no publish caller; still retrieve exceptions to avoid unretrieved task errors
        if not task.cancelled():
            task.exception()

    def batch(self, key: str) -> list[Entry]:
        rows = self.pending[key]
        if not rows:
            return []
        batch = []
        for row in rows:
            if row.msg.sender_id != rows[0].msg.sender_id or len(batch) >= self.config.merge_max_messages:
                break
            batch.append(row)
        return batch

    def extended(self, batch: list[Entry]) -> bool:
        current = self.batch(batch[0].msg.chat.key)
        return len(current) > len(batch) and current[0].stored_id == batch[0].stored_id

    async def wait_change(self, key: str, seconds: float) -> None:
        if seconds <= 0:
            return
        event = self.changed[key]
        event.clear()
        timer = asyncio.create_task(self.clock.sleep(seconds))
        signal = asyncio.create_task(event.wait())
        try:
            await asyncio.wait((timer, signal), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (timer, signal):
                if not task.done():
                    task.cancel()
            await asyncio.gather(timer, signal, return_exceptions=True)

    async def settle(self, key: str) -> list[Entry]:
        while not self.closed:
            batch = self.batch(key)
            if not batch:
                return []
            # No debounce for passive-only messages; flush immediately on speaker change to avoid misattributing turns
            if (all(e.mode == "listen" for e in batch) or len(self.pending[key]) > len(batch)
                    or len(batch) >= self.config.merge_max_messages):
                return batch
            now = self.clock.utcnow().timestamp()
            # After 2+ consecutive messages, the user is sending a burst -- wait longer (median burst gap in direct chat is ~8s;
            # 4s catches only 17% of follow-ups vs. 43% at 6s)
            quiet = self.config.merge_quiet_s if len(batch) < 2 else max(self.config.merge_quiet_s,
                                                                         self.config.merge_burst_quiet_s)
            deadline = min(batch[0].received_at + self.config.merge_max_wait_s, batch[-1].received_at + quiet)
            if deadline <= now:
                return batch
            await self.wait_change(key, deadline - now)
        return []

    async def defer(self, batch: list[Entry], seconds: float, urgent: Callable[[InboundMessage], bool]) -> list[Entry]:
        key = batch[0].msg.chat.key
        async with self.locks[key]:
            if key not in self.due:
                self.due[key] = self.clock.utcnow().timestamp() + min(seconds, self.config.defer_max_s)
                await self._save(key)
        while not self.closed:
            # Turns have a message cap, but urgent follow-ups must still be able to wake a direct-chat wait
            current = self.pending[key] if batch[0].msg.chat.chat_type == "private" else self.batch(key)
            if any(urgent(e.msg) for e in current):
                break
            remaining = self.due[key] - self.clock.utcnow().timestamp()
            if remaining <= 0:
                break
            await self.wait_change(key, remaining)
        return await self.settle(key)

    async def _run(self, key: str) -> None:
        try:
            while self.pending[key] and not self.closed:
                batch = await self.settle(key)
                if not batch:
                    break
                consumed = await self.process(batch)
                if not consumed:
                    raise RuntimeError("the turn did not consume any message")
                commit = asyncio.create_task(self._consume(key, consumed))
                _, cancelled = await self._finish_transaction(commit)
                if cancelled:
                    raise asyncio.CancelledError
                await self.after(batch[0].msg.chat)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Do not retry infinitely; keep the original message and queue for recovery on the next message or restart
            log.exception("Turn processing failed; keeping pending items chat=%s", key)
            raise
        finally:
            # No await here so wakeups aren't lost between worker exit and spawning a new worker
            self.workers.pop(key, None)

    async def _consume(self, key: str, consumed: list[Entry]) -> None:
        async with self.locks[key]:
            ids = {e.stored_id for e in consumed}
            remaining = [e for e in self.pending[key] if e.stored_id not in ids]
            if self.state is not None:
                await self.state.set(PREFIX + key, {"rows": self._entry_rows(remaining), "due": None},
                                     self.clock.utcnow())
            # Persist before updating memory so a save failure cannot let the next inbound message overwrite unconsumed items
            self.pending[key] = remaining
            self.due.pop(key, None)

    def _rows(self, key: str) -> list[dict]:
        return self._entry_rows(self.pending[key])

    @staticmethod
    def _entry_rows(entries: list[Entry]) -> list[dict]:
        rows = []
        for entry in entries:
            data = asdict(entry.msg)
            data["sent_at"] = entry.msg.sent_at.isoformat()
            rows.append({"message": data, "stored_id": entry.stored_id, "received_at": entry.received_at})
        return rows

    @staticmethod
    def decode_row(row: dict) -> InboundMessage:
        """Inverse of _entry_rows: reconstruct an inbound message from a persisted row."""
        values = dict(row["message"])
        values["chat"] = ChatRef(**values["chat"])
        values["segments"] = tuple(Segment(**s) for s in values["segments"])
        values["sent_at"] = datetime.fromisoformat(values["sent_at"])
        return InboundMessage(**values)

    def busy(self, key: str) -> bool:
        """Return whether this chat currently has queued or in-flight messages."""
        worker = self.workers.get(key)
        return bool(self.pending.get(key)) or (worker is not None and not worker.done())

    async def _save(self, key: str) -> None:
        if self.state is None:
            return
        await self.state.set(PREFIX + key, {"rows": self._rows(key), "due": self.due.get(key)}, self.clock.utcnow())

    async def _load(self, key: str) -> None:
        """Caller holds lifecycle and chat locks; loads at most once per instance to avoid re-recovering consumed items."""
        if key in self._loaded:
            return
        data = await self.state.get(PREFIX + key) if self.state is not None else None
        if data is None:
            self._loaded.add(key)
            return
        now = self.clock.utcnow().timestamp()
        entries = []
        for row in data.get("rows", []):
            msg = self.decode_row(row)
            mode = self.mode_for(msg)
            if (msg.chat.key == key and mode != "ignore"
                    and 0 <= now - row["received_at"] <= self.config.pending_expiry_s):
                entries.append(Entry(msg, int(row["stored_id"]), mode, row["received_at"]))
        due = float(data["due"]) if entries and data.get("due") is not None else None
        # Deactivate expired items from pending state without deleting the original messages
        await self.state.set(PREFIX + key, {"rows": self._entry_rows(entries), "due": due}, self.clock.utcnow())
        self.pending[key] = entries
        if due is not None:
            self.due[key] = due
        else:
            self.due.pop(key, None)
        self._loaded.add(key)

    async def restore(self) -> None:
        async with self._lifecycle:
            if self.closed or self.state is None:
                return
            for state_key in await self.state.list_prefix(PREFIX):
                key = state_key[len(PREFIX):]
                async with self.locks[key]:
                    try:
                        await self._load(key)
                    except (KeyError, TypeError, ValueError):
                        log.exception("Failed to recover pending queue chat=%s; original records preserved", key)
                        continue
                    if self.pending[key]:
                        self._start(key)

    async def close(self) -> None:
        self.closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        _, cancelled = await self._finish_transaction(self._close_task)
        if cancelled:
            raise asyncio.CancelledError

    async def _close(self) -> None:
        # Wait for all in-flight intake transactions and recoveries to finish before closing the database
        async with self._lifecycle:
            pass
        tasks = list(self.workers.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
