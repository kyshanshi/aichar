"""A failed start can be retried; a failed send must not silently drop the stored messages that still need an answer."""
import asyncio

import pytest

from aichar.conversation.turns import PREFIX
from aichar.storage import MessageRepo, StateRepo
from aichar.transport.base import TransportError

from .conftest import FakeProvider, ok, private_msg
from .test_turns import harness


async def test_restore_failure_can_retry_and_concurrent_start_runs_once(harness, monkeypatch):
    _, make, _ = harness
    service, _ = make()
    calls = 0
    entered, release = asyncio.Event(), asyncio.Event()

    async def restore():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary database failure")
        entered.set()
        await release.wait()

    monkeypatch.setattr(service._turns, "restore", restore)
    with pytest.raises(RuntimeError):
        await service.start()
    assert not service._started
    first = asyncio.create_task(service.start())
    await entered.wait()
    second = asyncio.create_task(service.start())
    release.set()
    await asyncio.gather(first, second)
    assert calls == 2 and service._started


async def test_start_after_close_does_not_restore(harness, monkeypatch):
    _, make, _ = harness
    service, _ = make()

    async def restore():
        pytest.fail("closed service must not restore")

    monkeypatch.setattr(service._turns, "restore", restore)
    await service.close()
    await service.start()
    assert not service._started


async def test_failed_first_send_keeps_pending_without_background_retry(db, transport, harness):
    _, make, send = harness
    service, provider = make(merge_quiet_s=0)
    transport.fail = True
    msg = private_msg("please keep my question", "first")
    with pytest.raises(TransportError):
        await send(service, msg)
    payload = await StateRepo(db).get(PREFIX + msg.chat.key)
    assert len(payload["rows"]) == len(service._turns.pending[msg.chat.key]) == 1
    assert len(provider.calls) == 1 and not service._turns.workers
    assert [m.role for m in await MessageRepo(db).recent(msg.chat, 10)] == ["user"]

    transport.fail = False
    await send(service, private_msg("and one more thing", "second"))
    assert len(provider.calls) == 2
    assert provider.calls[-1]["messages"][-1].content.startswith("please keep my question\nand one more thing")
    assert (await StateRepo(db).get(PREFIX + msg.chat.key))["rows"] == []


async def test_partial_send_consumes_batch_without_replaying_sent_part(db, transport, harness, monkeypatch):
    _, make, send = harness
    service, _ = make(FakeProvider([ok("delivered\nnot delivered")]), merge_quiet_s=0)
    original = transport.send

    async def flaky(message):
        if transport.sent:
            raise TransportError("second part failed")
        await original(message)

    monkeypatch.setattr(transport, "send", flaky)
    msg = private_msg("answer in two messages", "partial")
    await send(service, msg)
    assert [m.text for m in transport.sent] == ["delivered"]
    assert (await MessageRepo(db).recent(msg.chat, 10))[-1].text == "delivered"
    assert (await StateRepo(db).get(PREFIX + msg.chat.key))["rows"] == []
