"""Receiving and queueing as one atomic step; uses a temporary test database only."""
import asyncio

import pytest
from sqlalchemy import event

from aichar.conversation.turns import Entry, PREFIX, TurnBuffer
from aichar.core.config import ConversationConfig
from aichar.storage.repos import MessageRepo, StateRepo

from .conftest import private_msg


async def noop(chat):
    pass


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_failed_pending_write_rolls_back_inbound(db, clock, failure):
    msg = private_msg("must not leave an orphaned message")
    repo = MessageRepo(db)

    def fail_state(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO state"):
            raise failure("simulated interruption while writing the queue")

    event.listen(db.engine.sync_engine, "before_cursor_execute", fail_state)
    try:
        with pytest.raises(failure):
            await repo.add_inbound_pending(
                msg, state_key=PREFIX + msg.chat.key, previous_rows=[], due=None,
                received_at=clock.utcnow().timestamp(), now=clock.utcnow(),
            )
    finally:
        event.remove(db.engine.sync_engine, "before_cursor_execute", fail_state)
    assert await repo.recent(msg.chat, 10) == []
    assert await StateRepo(db).get(PREFIX + msg.chat.key) is None


async def test_atomic_insert_preserves_previous_rows_and_due(db, clock):
    repo, state = MessageRepo(db), StateRepo(db)
    first, second = private_msg("first line", "1"), private_msg("second line", "2")
    key = PREFIX + first.chat.key
    first_id = await repo.add_inbound_pending(
        first, state_key=key, previous_rows=[], due=123.0,
        received_at=clock.utcnow().timestamp(), now=clock.utcnow(),
    )
    previous = (await state.get(key))["rows"]
    second_id = await repo.add_inbound_pending(
        second, state_key=key, previous_rows=previous, due=123.0,
        received_at=clock.utcnow().timestamp(), now=clock.utcnow(),
    )
    payload = await state.get(key)
    assert [r["stored_id"] for r in payload["rows"]] == [first_id, second_id]
    assert len(previous) == 1
    assert payload["due"] == 123.0


async def test_cancel_receive_during_commit_keeps_persisted_and_memory_queue(db, clock):
    entered, release, processing = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class SlowRepo(MessageRepo):
        async def add_inbound_pending(self, *args, **kwargs):
            entered.set()
            await release.wait()
            return await super().add_inbound_pending(*args, **kwargs)

    async def process(batch):
        processing.set()
        await asyncio.Event().wait()
        return batch

    msg = private_msg("caller cancelled during the commit")
    buf = TurnBuffer(SlowRepo(db), StateRepo(db), clock,
                     ConversationConfig(merge_quiet_s=0), process, lambda m: "reply", noop)
    task = asyncio.create_task(buf.receive(msg, "reply"))
    await entered.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await processing.wait()
    assert len(buf.pending[msg.chat.key]) == 1
    payload = await StateRepo(db).get(PREFIX + msg.chat.key)
    assert payload["rows"][0]["stored_id"] == buf.pending[msg.chat.key][0].stored_id
    await buf.close()
    assert len((await StateRepo(db).get(PREFIX + msg.chat.key))["rows"]) == 1


async def test_receive_failure_does_not_change_memory_queue(db, clock):
    class BrokenRepo(MessageRepo):
        async def add_inbound_pending(self, *args, **kwargs):
            raise RuntimeError("commit failed")

    msg = private_msg("write failed")
    buf = TurnBuffer(BrokenRepo(db), StateRepo(db), clock, ConversationConfig(),
                     None, lambda m: "reply", noop)
    with pytest.raises(RuntimeError):
        await buf.receive(msg, "reply")
    assert not buf.pending[msg.chat.key] and not buf.workers
    assert await MessageRepo(db).recent(msg.chat, 10) == []


async def test_urgent_beyond_batch_limit_wakes_defer(db, clock):
    buf = TurnBuffer(MessageRepo(db), None, clock,
                     ConversationConfig(merge_quiet_s=0, merge_max_messages=2),
                     None, lambda m: "reply", noop)
    rows = [private_msg("normal", "1"), private_msg("normal", "2"), private_msg("urgent", "3")]
    key = rows[0].chat.key
    buf.pending[key] = [Entry(msg, i + 1, "reply", clock.utcnow().timestamp()) for i, msg in enumerate(rows)]
    batch = await buf.defer(buf.batch(key), 120, lambda m: "urgent" in m.text)
    assert len(batch) == 2
    assert clock.slept == []
