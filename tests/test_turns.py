"""Real async interleaving tests for conversation turns: simulated time is advanced by the test instead of waiting three seconds or two minutes."""
import asyncio
import dataclasses
from datetime import datetime
from pathlib import Path

import pytest

from aichar.character import PromptBuilder, load_persona
from aichar.conversation.advisor import Advice
from aichar.conversation.service import ConversationService
from aichar.conversation.turns import PREFIX
from aichar.core.clock import FakeClock
from aichar.core.config import ConversationConfig
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo, StateRepo

from .conftest import TZ, FakeProvider, group_msg, make_router, ok, private_msg

PERSONA = load_persona(Path(__file__).resolve().parents[1] / "config/persona.example.yaml")


class ControlledClock(FakeClock):
    def __init__(self):
        super().__init__(datetime(2026, 11, 15, 21, 0, tzinfo=TZ))
        self.waiters = []

    async def sleep(self, seconds):
        self.slept.append(seconds)
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        future = asyncio.get_running_loop().create_future()
        self.waiters.append((self.utcnow().timestamp() + seconds, future))
        try:
            await future
        finally:
            self.waiters = [(at, f) for at, f in self.waiters if f is not future]

    def advance(self, seconds=0, **kwargs):
        super().advance(seconds, **kwargs)
        for deadline, future in self.waiters:
            if deadline <= self.utcnow().timestamp() and not future.done():
                future.set_result(None)


async def until(predicate):
    """Yield the event loop only so SQLite worker threads can return; do not drive logic with wall-clock time."""
    async def poll():
        while not predicate():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(poll(), 3)


class Defers:
    def __init__(self):
        self.seen = []
        self.sent = []

    async def assess(self, msg, context=""):
        self.seen.append(msg.text)
        return Advice(defer_s=120)

    async def after_reply(self, msg, text):
        self.sent.append((msg.text, text))


@pytest.fixture
async def harness(db, transport):
    clock = ControlledClock()
    services, tasks = [], []

    def make(provider=None, advisor=None, **cfg):
        provider = provider or FakeProvider([ok("got it")])
        config = ConversationConfig(**{
            "reply_delay_min_s": 0, "reply_delay_max_s": 0, "typing_chars_per_s": 0, **cfg,
        })
        service = ConversationService(
            bus=EventBus(), transport=transport, router=make_router(db, clock, provider),
            messages=MessageRepo(db), state=StateRepo(db), prompts=PromptBuilder(PERSONA),
            clock=clock, config=config, advisor=advisor,
        )
        services.append(service)
        return service, provider

    def send(service, msg):
        msg = dataclasses.replace(msg, sent_at=clock.utcnow())
        task = asyncio.create_task(service.handle(msg))
        tasks.append(task)
        return task

    yield clock, make, send
    for service in services:
        await service.close()
    await asyncio.gather(*tasks, return_exceptions=True)


async def queued(service, size, key="fake:private:1001"):
    await until(lambda: len(service._turns.pending[key]) == size and key in service._turns.workers)


async def finished(service):
    await until(lambda: not service._turns.workers)


async def test_burst_is_stored_immediately_and_prompt_has_each_piece_once(db, transport, harness):
    clock, make, send = harness
    service, provider = make()
    send(service, private_msg("I ran into someone today", "1"))
    await queued(service, 1)
    await until(lambda: bool(clock.waiters))
    assert [m.text for m in await MessageRepo(db).recent(private_msg("").chat, 10)] == ["I ran into someone today"]
    assert provider.calls == []
    clock.advance(1)
    send(service, private_msg("looked a lot like you", "2"))
    await queued(service, 2)
    clock.advance(1)
    send(service, private_msg("except he had white hair", "3"))
    await queued(service, 3)
    await until(lambda: any(at == clock.utcnow().timestamp() + 3 for at, _ in clock.waiters))
    clock.advance(2)
    await asyncio.sleep(0)
    assert provider.calls == []
    clock.advance(1)
    await finished(service)
    assert len(provider.calls) == 1 and len(transport.sent) == 1
    prompt = provider.calls[0]["messages"][-1].content
    assert prompt.startswith("I ran into someone today\nlooked a lot like you\nexcept he had white hair\n\n")
    assert all(prompt.count(text) == 1 for text in ["I ran into someone today", "looked a lot like you", "except he had white hair"])
    rows = await MessageRepo(db).recent(private_msg("").chat, 10)
    assert [m.role for m in rows] == ["user", "user", "user", "assistant"]


async def test_burst_waits_longer_once_two_messages_are_in(db, transport, harness):
    # wait longer when they send messages back to back (3s after the first, 6s once two or more arrive)
    clock, make, send = harness
    service, provider = make(merge_quiet_s=3, merge_burst_quiet_s=6)
    send(service, private_msg("I ran into someone today", "1"))
    await queued(service, 1)
    await until(lambda: any(at == clock.utcnow().timestamp() + 3 for at, _ in clock.waiters))
    clock.advance(1)
    send(service, private_msg("looked a lot like you", "2"))
    await queued(service, 2)
    await until(lambda: any(at == clock.utcnow().timestamp() + 6 for at, _ in clock.waiters))
    clock.advance(4)
    await asyncio.sleep(0)
    assert provider.calls == []  # previously started thinking after a 3s pause
    clock.advance(2)
    await finished(service)
    assert len(provider.calls) == 1


async def test_same_platform_message_is_deduplicated_while_pending(db, harness):
    clock, make, send = harness
    service, provider = make()
    send(service, private_msg("original message", "same"))
    await queued(service, 1)
    duplicate = send(service, private_msg("original message", "same"))
    await asyncio.wait_for(duplicate, 3)
    assert len(service._turns.pending["fake:private:1001"]) == 1
    await until(lambda: bool(clock.waiters))
    clock.advance(3)
    await finished(service)
    assert len(provider.calls) == 1
    assert len(await MessageRepo(db).recent(private_msg("").chat, 10)) == 2


async def test_group_speakers_are_not_merged(harness, transport):
    clock, make, send = harness
    service, provider = make(groups={"9001": {"watch": True}})
    first = group_msg("question A", mentioned=True)
    second = dataclasses.replace(group_msg("question B", mentioned=True, msg_id="2"), sender_id="2002", sender_name="Yuri")
    send(service, first)
    await queued(service, 1, first.chat.key)
    send(service, second)
    await until(lambda: len(provider.calls) == 1)
    await until(lambda: bool(clock.waiters))
    clock.advance(3)
    await finished(service)
    assert len(provider.calls) == 2 and len(transport.sent) == 2
    assert provider.calls[0]["messages"][-1].content.startswith("Walt: question A")
    assert "question B" not in provider.calls[0]["messages"][-1].content
    assert provider.calls[1]["messages"][-1].content.startswith("Yuri: question B")
    assert any(m.role == "assistant" and m.content == "got it" for m in provider.calls[1]["messages"])


async def test_maximum_window_prevents_endless_debounce(harness):
    clock, make, send = harness
    service, provider = make(merge_max_wait_s=6)
    for i in range(3):
        send(service, private_msg(f"part {i}", str(i)))
        await queued(service, i + 1)
        await until(lambda: bool(clock.waiters))
        clock.advance(2)
    await finished(service)
    assert len(provider.calls) == 1
    assert all(f"part {i}" in provider.calls[0]["messages"][-1].content for i in range(3))


async def test_generation_gets_two_refreshes_and_merges_later_input(harness, transport):
    clock, make, send = harness
    gates = [asyncio.Event(), asyncio.Event()]

    class Gated(FakeProvider):
        async def complete(self, **kwargs):
            result = await super().complete(**kwargs)
            index = len(self.calls) - 1
            if index < 2:
                await gates[index].wait()
            return result

    service, provider = make(Gated([ok("old reply"), ok("merged reply"), ok("new turn")]), merge_quiet_s=0)
    send(service, private_msg("first line", "1"))
    await until(lambda: len(provider.calls) == 1)
    send(service, private_msg("second line", "2"))
    await queued(service, 2)
    gates[0].set()
    await until(lambda: len(provider.calls) == 2)
    send(service, private_msg("third line", "3"))
    await queued(service, 3)
    gates[1].set()
    await finished(service)
    # retry at most twice: the third line arrives during the second generation and merges into the same reply
    assert [m.text for m in transport.sent] == ["new turn"]
    assert len(provider.calls) == 3
    assert provider.calls[1]["messages"][-1].content.startswith("first line\nsecond line")
    assert provider.calls[2]["messages"][-1].content.startswith("first line\nsecond line\nthird line")
    assert "[They sent " in provider.calls[2]["messages"][-1].content


async def test_new_input_during_typing_stops_unsent_parts(db, harness, transport):
    clock, make, send = harness
    service, provider = make(FakeProvider([ok("first part\nstale second part"), ok("reply to follow-up")]),
                             merge_quiet_s=0, typing_chars_per_s=4)
    send(service, private_msg("original question", "1"))
    await until(lambda: bool(clock.waiters))
    clock.advance(3)
    await until(lambda: len(transport.sent) == 1 and bool(clock.waiters))
    send(service, private_msg("extra details", "2"))
    await queued(service, 2)
    clock.advance(10)
    await until(lambda: len(provider.calls) == 2 and bool(clock.waiters))
    clock.advance(10)
    await finished(service)
    assert [m.text for m in transport.sent] == ["first part", "reply to follow-up"]
    assert any(m.role == "assistant" and m.content == "first part" for m in provider.calls[1]["messages"])
    assert "stale second part" not in [m.text for m in await MessageRepo(db).recent(private_msg("").chat, 10)]


async def test_defer_waits_once_without_model_call_or_rejection(harness, transport):
    clock, make, send = harness
    advisor = Defers()
    service, provider = make(advisor=advisor, merge_quiet_s=0)
    send(service, private_msg("got a minute to chat?", "1"))
    key = "fake:private:1001"
    await until(lambda: key in service._turns.due and bool(clock.waiters))
    due = service._turns.due[key]
    assert provider.calls == [] and transport.sent == []
    clock.advance(100)
    send(service, private_msg("one more thing to add", "2"))
    await queued(service, 2)
    await until(lambda: any(at == due for at, _ in clock.waiters))
    assert service._turns.due[key] == due
    assert provider.calls == [] and transport.sent == []
    clock.advance(20)
    await finished(service)
    assert len(provider.calls) == 1 and len(transport.sent) == 1
    assert provider.calls[0]["messages"][-1].content.startswith("got a minute to chat?\none more thing to add")
    assert len(advisor.sent) == 1


async def test_urgent_followup_wakes_deferred_turn(harness):
    clock, make, send = harness
    service, provider = make(advisor=Defers(), merge_quiet_s=0)
    send(service, private_msg("just chatting", "1"))
    await until(lambda: bool(service._turns.due) and bool(clock.waiters))
    clock.advance(5)
    send(service, private_msg("urgent, take a look right away", "2"))
    await finished_after_send(service, provider)
    assert len(provider.calls) == 1
    assert "urgent, take a look right away" in provider.calls[0]["messages"][-1].content
    assert clock.slept and clock.utcnow().hour == 21 and clock.utcnow().minute < 2  # did not wait two minutes


async def finished_after_send(service, provider):
    await until(lambda: bool(provider.calls))
    await finished(service)


async def test_closing_and_restoring_keeps_remaining_defer(db, harness):
    clock, make, send = harness
    service, provider = make(advisor=Defers(), merge_quiet_s=0)
    msg = private_msg("talk when I'm back", "1")
    send(service, msg)
    await until(lambda: bool(service._turns.due) and bool(clock.waiters))
    due = service._turns.due[msg.chat.key]
    clock.advance(40)
    await service.close()
    stored = await StateRepo(db).get(PREFIX + msg.chat.key)
    assert stored["rows"] and stored["due"] == due
    restored, provider2 = make(advisor=Defers(), merge_quiet_s=0)
    await restored.start()
    await until(lambda: bool(clock.waiters))
    assert provider.calls == provider2.calls == []
    assert restored._turns.due[msg.chat.key] == due
    clock.advance(80)
    await finished(restored)
    assert len(provider2.calls) == 1
    assert (await StateRepo(db).get(PREFIX + msg.chat.key))["rows"] == []


@pytest.mark.parametrize("reason", ["expired", "revoked"])
async def test_restart_drops_stale_or_no_longer_permitted_pending_but_keeps_history(db, harness, reason):
    clock, make, send = harness
    service, provider = make(groups={"9001": {"watch": True}}, pending_expiry_s=60)
    msg = group_msg("reply in a bit", mentioned=True)
    send(service, msg)
    await queued(service, 1, msg.chat.key)
    await until(lambda: bool(clock.waiters))
    await service.close()
    if reason == "expired":
        clock.advance(61)
    cfg = {"9001": {"watch": True}} if reason == "expired" else {}
    restored, provider2 = make(groups=cfg, pending_expiry_s=60)
    await restored.start()
    assert restored._turns.workers == {}
    assert provider.calls == provider2.calls == []
    assert [m.text for m in await MessageRepo(db).recent(msg.chat, 10)] == ["reply in a bit"]
    assert (await StateRepo(db).get(PREFIX + msg.chat.key))["rows"] == []


async def test_cancelling_one_caller_does_not_cancel_shared_turn(harness, transport):
    clock, make, send = harness
    service, provider = make()
    task = send(service, private_msg("part one", "1"))
    await queued(service, 1)
    await until(lambda: bool(clock.waiters))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    send(service, private_msg("part two", "2"))
    await queued(service, 2)
    await until(lambda: bool(clock.waiters))
    clock.advance(3)
    await finished(service)
    assert len(provider.calls) == len(transport.sent) == 1


async def test_private_skip_marker_is_not_sent(harness, transport):
    _, make, send = harness
    service, provider = make(FakeProvider([ok("(skip)")]), merge_quiet_s=0)
    await send(service, private_msg("alright then, that's it for now", "1"))
    assert len(provider.calls) == 1 and transport.sent == []


async def test_acknowledgement_closes_statement_but_answers_question(harness, transport):
    _, make, send = harness
    service, provider = make(FakeProvider([ok("see you tomorrow"), ok("need me to help?"), ok("go ahead")]), merge_quiet_s=0)
    await send(service, private_msg("talk tomorrow", "1"))
    await send(service, private_msg("ok", "2"))
    assert len(provider.calls) == 1 and len(transport.sent) == 1
    await send(service, private_msg("one more thing", "3"))
    await send(service, private_msg("ok", "4"))
    assert len(provider.calls) == 3


async def test_one_waiting_chat_does_not_block_another(harness, transport):
    clock, make, send = harness
    service, provider = make(advisor=Defers(), merge_quiet_s=0)
    send(service, private_msg("casual chat", "1"))
    await until(lambda: bool(service._turns.due) and bool(clock.waiters))
    other = send(service, private_msg("something urgent", "2", sender="2002"))
    await asyncio.wait_for(other, 3)
    assert len(provider.calls) == 1
    assert [m.chat.chat_id for m in transport.sent] == ["2002"]
    assert service._turns.pending["fake:private:1001"]
    clock.advance(120)
    await finished(service)
    assert [m.chat.chat_id for m in transport.sent] == ["2002", "1001"]


async def test_message_count_cap_ends_batch_without_losing_messages(harness, transport):
    clock, make, send = harness
    service, provider = make(merge_max_messages=2)
    send(service, private_msg("first bubble", "1"))
    await queued(service, 1)
    send(service, private_msg("second bubble", "2"))
    await until(lambda: len(provider.calls) == 1)
    await finished(service)
    # generate as soon as the message cap is reached without waiting for quiet time
    assert len(transport.sent) == 1
    assert provider.calls[0]["messages"][-1].content.startswith("first bubble\nsecond bubble")
    send(service, private_msg("third bubble", "3"))
    await queued(service, 1)
    await until(lambda: bool(clock.waiters))
    clock.advance(3)
    await finished(service)
    assert len(provider.calls) == len(transport.sent) == 2
