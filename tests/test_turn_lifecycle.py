"""Starting, receiving and shutting down the queue in overlapping order; uses a temporary database and no platform."""
import asyncio

import pytest

from aichar.conversation.turns import PREFIX, TurnBuffer
from aichar.core.config import ConversationConfig
from aichar.storage import MessageRepo, StateRepo

from .conftest import private_msg


async def noop(chat):
    pass


async def hold(batch):
    await asyncio.Event().wait()
    return batch


def buffer(db, clock, *, messages=None, state=None, process=hold):
    return TurnBuffer(messages or MessageRepo(db), state or StateRepo(db), clock,
                      ConversationConfig(merge_quiet_s=0), process, lambda msg: "reply", noop)


async def seed(db, clock):
    msg = private_msg("unanswered before the restart", "old")
    row_id = await MessageRepo(db).add_inbound_pending(
        msg, state_key=PREFIX + msg.chat.key, previous_rows=[], due=clock.utcnow().timestamp() + 120,
        received_at=clock.utcnow().timestamp(), now=clock.utcnow(),
    )
    return msg, row_id


async def test_first_receive_preserves_old_queue_before_restore(db, clock):
    old, old_id = await seed(db, clock)
    entered = asyncio.Event()

    async def process(batch):
        entered.set()
        return await hold(batch)

    buf = buffer(db, clock, process=process)
    task = asyncio.create_task(buf.receive(private_msg("new message", "new"), "reply"))
    await asyncio.wait_for(entered.wait(), 3)
    await buf.restore()
    payload = await StateRepo(db).get(PREFIX + old.chat.key)
    assert len(payload["rows"]) == 2
    assert payload["rows"][0]["stored_id"] == old_id
    assert payload["due"] == clock.utcnow().timestamp() + 120
    assert [e.msg.platform_msg_id for e in buf.pending[old.chat.key]] == ["old", "new"]
    await buf.close()
    await task


async def test_restore_blocks_concurrent_receive_without_overwriting(db, clock):
    old, _ = await seed(db, clock)
    entered, release, processing = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class SlowState(StateRepo):
        async def list_prefix(self, prefix):
            snapshot = await super().list_prefix(prefix)
            entered.set()
            await release.wait()
            return snapshot

    async def process(batch):
        processing.set()
        return await hold(batch)

    buf = buffer(db, clock, state=SlowState(db), process=process)
    restoring = asyncio.create_task(buf.restore())
    await entered.wait()
    receiving = asyncio.create_task(buf.receive(private_msg("new message at the same time", "new"), "reply"))
    release.set()
    await restoring
    await processing.wait()
    # Wait until the receiving transaction is over, without relying on the clock.
    async def joined():
        while len(buf.pending[old.chat.key]) != 2:
            await asyncio.sleep(0.001)
    await asyncio.wait_for(joined(), 3)
    assert len((await StateRepo(db).get(PREFIX + old.chat.key))["rows"]) == 2
    await buf.close()
    await receiving


async def test_close_waits_for_repeatedly_cancelled_receive_commit(db, clock):
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowRepo(MessageRepo):
        async def add_inbound_pending(self, *args, **kwargs):
            entered.set()
            await release.wait()
            return await super().add_inbound_pending(*args, **kwargs)

    buf = buffer(db, clock, messages=SlowRepo(db))
    msg = private_msg("the commit has to finish")
    receiving = asyncio.create_task(buf.receive(msg, "reply"))
    await entered.wait()
    receiving.cancel()
    await asyncio.sleep(0)
    receiving.cancel()
    closing = asyncio.create_task(buf.close())
    await asyncio.sleep(0)
    assert not closing.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await receiving
    await closing
    assert not buf.workers
    assert len(buf.pending[msg.chat.key]) == 1
    assert len((await StateRepo(db).get(PREFIX + msg.chat.key))["rows"]) == 1


async def test_close_during_restore_never_starts_worker(db, clock):
    old, _ = await seed(db, clock)
    entered, release = asyncio.Event(), asyncio.Event()
    called = []

    class SlowState(StateRepo):
        async def list_prefix(self, prefix):
            entered.set()
            await release.wait()
            return await super().list_prefix(prefix)

    async def process(batch):
        called.append(batch)
        return batch

    buf = buffer(db, clock, state=SlowState(db), process=process)
    restoring = asyncio.create_task(buf.restore())
    await entered.wait()
    closing = asyncio.create_task(buf.close())
    await asyncio.sleep(0)
    assert not closing.done()
    release.set()
    await asyncio.gather(restoring, closing)
    assert not buf.workers and not called
    assert len((await StateRepo(db).get(PREFIX + old.chat.key))["rows"]) == 1
    await buf.receive(private_msg("new message after shutdown", "late"), "reply")
    assert len(await MessageRepo(db).recent(old.chat, 10)) == 1


async def test_failed_consumption_save_keeps_memory_and_persisted_queue(db, clock):
    class FailingState(StateRepo):
        async def set(self, key, value, now):
            if not value["rows"]:
                raise RuntimeError("clearing the queue failed")
            return await super().set(key, value, now)

    async def process(batch):
        return batch

    buf = buffer(db, clock, state=FailingState(db), process=process)
    msg = private_msg("still pending after a failed save")
    with pytest.raises(RuntimeError, match="clearing the queue failed"):
        await buf.receive(msg, "reply")
    assert len(buf.pending[msg.chat.key]) == 1
    assert len((await StateRepo(db).get(PREFIX + msg.chat.key))["rows"]) == 1
    await buf.close()


async def test_repeated_restore_does_not_replay_consumed_messages(db, clock):
    old, _ = await seed(db, clock)
    processed = []

    async def process(batch):
        processed.extend(batch)
        return batch

    buf = buffer(db, clock, process=process)
    await buf.restore()
    await asyncio.gather(*list(buf.workers.values()))
    await buf.restore()
    assert len(processed) == 1
    assert not buf.workers
    assert (await StateRepo(db).get(PREFIX + old.chat.key))["rows"] == []
    await buf.close()


async def test_close_waits_for_consumption_commit_even_if_close_is_cancelled(db, clock):
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowState(StateRepo):
        async def set(self, key, value, now):
            if not value["rows"]:
                entered.set()
                await release.wait()
            return await super().set(key, value, now)

    async def process(batch):
        return batch

    buf = buffer(db, clock, state=SlowState(db), process=process)
    msg = private_msg("clearing the queue waits for the transaction too")
    receiving = asyncio.create_task(buf.receive(msg, "reply"))
    await entered.wait()
    closing = asyncio.create_task(buf.close())
    await asyncio.sleep(0)
    closing.cancel()
    await asyncio.sleep(0)
    closing.cancel()
    await asyncio.sleep(0)
    assert not closing.done()
    assert len(buf.pending[msg.chat.key]) == 1
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await receiving
    assert not buf.pending[msg.chat.key] and not buf.workers
    assert (await StateRepo(db).get(PREFIX + msg.chat.key))["rows"] == []
    await buf.close()  # Idempotent: does not cancel finished tasks again.


async def test_duplicate_on_first_receive_wakes_persisted_queue(db, clock):
    old, _ = await seed(db, clock)
    called = asyncio.Event()

    async def process(batch):
        called.set()
        return batch

    buf = buffer(db, clock, process=process)
    await buf.receive(old, "reply")
    await asyncio.wait_for(called.wait(), 3)
    await asyncio.gather(*list(buf.workers.values()))
    assert len(await MessageRepo(db).recent(old.chat, 10)) == 1
    assert (await StateRepo(db).get(PREFIX + old.chat.key))["rows"] == []
    await buf.close()
