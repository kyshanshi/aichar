"""Messages that arrive while a reply is being written, in direct chat and groups: fake model, controllable clock, temporary database, no platform."""
import asyncio
import dataclasses

import pytest

from aichar.conversation.advisor import Advice
from aichar.storage import MessageRepo
from aichar.transport.base import TransportError

from .conftest import FakeProvider, group_msg, ok, private_msg
from .test_turns import Defers, finished, harness, queued, until


class RecordingAdvisor:
    def __init__(self):
        self.assessed = []
        self.sent = []

    async def assess(self, msg, context=""):
        self.assessed.append(msg)
        return Advice(situation="appraisal of this turn")

    async def after_reply(self, msg, text):
        self.sent.append((msg, text))


async def test_group_refresh_switches_to_directed_without_second_appraisal(harness, transport):
    _, make, send = harness
    gate = asyncio.Event()

    class FirstGated(FakeProvider):
        async def complete(self, **kwargs):
            result = await super().complete(**kwargs)
            if len(self.calls) == 1:
                await gate.wait()
            return result

    advisor = RecordingAdvisor()
    service, provider = make(FirstGated([ok("outdated remark"), ok("answering your question")]), advisor=advisor,
                             merge_quiet_s=0, groups={"9001": {"watch": True, "interject": True}})
    first = group_msg("the view here is great", mentioned=False, msg_id="1")
    send(service, first)
    await until(lambda: len(provider.calls) == 1)
    send(service, group_msg("what do you think", mentioned=True, msg_id="2"))
    await queued(service, 2, first.chat.key)
    gate.set()
    await finished(service)

    assert len(provider.calls) == 2
    assert "nobody called you" in provider.calls[0]["messages"][-1].content
    refreshed = provider.calls[1]["messages"][-1].content
    assert "someone is calling you" in refreshed and "nobody called you" not in refreshed
    assert "[Interject]" not in refreshed
    assert refreshed.count("the view here is great") == refreshed.count("what do you think") == 1
    assert len(advisor.assessed) == 1  # writing the reply again must not apply the same emotional event twice
    assert len(advisor.sent) == 1 and advisor.sent[0][0].mentioned_me
    assert [m.text for m in transport.sent] == ["answering your question"]
    assert first.chat.key not in service._interject_last


async def test_second_generation_followup_is_next_turn_once_with_sent_history(db, harness, transport):
    _, make, send = harness
    gates = [asyncio.Event(), asyncio.Event()]

    class TwoGated(FakeProvider):
        async def complete(self, **kwargs):
            result = await super().complete(**kwargs)
            index = len(self.calls) - 1
            if index < 2:
                await gates[index].wait()
            return result

    advisor = RecordingAdvisor()
    service, provider = make(TwoGated([ok("outdated"), ok("reply to both"), ok("third reply")]),
                             advisor=advisor, merge_quiet_s=0)
    for index, text in enumerate(["the first words", "one addition", "another addition"]):
        send(service, private_msg(text, str(index)))
        await queued(service, index + 1)
        if index == 0:
            await until(lambda: len(provider.calls) == 1)
        if index == 1:
            gates[0].set()
            await until(lambda: len(provider.calls) == 2)
    gates[1].set()
    await finished(service)

    # at most two restarts: what arrives during the second attempt still goes into the same reply instead of a new turn
    assert len(provider.calls) == 3
    second = "\n".join(m.content for m in provider.calls[1]["messages"])
    third = provider.calls[2]["messages"][-1].content
    assert "another addition" not in second
    assert all(third.count(text) == 1 for text in ["the first words", "one addition", "another addition"])
    assert len(advisor.assessed) == 1 and len(advisor.sent) == 1  # emotions are appraised once per turn
    assert [m.text for m in transport.sent] == ["third reply"]
    rows = await MessageRepo(db).recent(private_msg("").chat, 10)
    assert [m.text for m in rows if m.role == "user"] == ["the first words", "one addition", "another addition"]


async def test_listened_group_context_retains_speaker_identity(harness, transport):
    _, make, send = harness
    advisor = RecordingAdvisor()
    service, provider = make(advisor=advisor, merge_quiet_s=0, groups={"9001": {"watch": True}})
    await send(service, group_msg("I want to go hiking", mentioned=False, msg_id="1"))
    assert provider.calls == [] and advisor.assessed == []
    next_msg = dataclasses.replace(group_msg("are you coming", mentioned=True, msg_id="2"),
                                   sender_id="2002", sender_name="Yuri")
    await send(service, next_msg)
    text = "\n".join(m.content for m in provider.calls[0]["messages"] if m.role == "user")
    assert "Walt: I want to go hiking" in text and "Yuri: are you coming" in text
    assert "Yuri: I want to go hiking" not in text
    assert len(transport.sent) == 1
    assert [m.sender_id for m in advisor.assessed] == ["2002"]


async def test_partial_reply_only_charges_sent_text_and_next_turn_sees_it(db, harness, transport):
    clock, make, send = harness
    advisor = RecordingAdvisor()
    service, provider = make(FakeProvider([ok("already sent\noutdated rest"), ok("reply to the addition")]),
                             advisor=advisor, merge_quiet_s=0, typing_chars_per_s=4)
    send(service, private_msg("let me say this first", "1"))
    await until(lambda: bool(clock.waiters))
    clock.advance(3)
    await until(lambda: len(transport.sent) == 1 and bool(clock.waiters))
    send(service, private_msg("and one more thing", "2"))
    await queued(service, 2)
    clock.advance(10)
    await until(lambda: len(provider.calls) == 2 and bool(clock.waiters))
    clock.advance(10)
    await finished(service)
    assert [text for _, text in advisor.sent] == ["already sent", "reply to the addition"]
    assert any(m.role == "assistant" and m.content == "already sent" for m in provider.calls[1]["messages"])
    assert "outdated rest" not in "\n".join(m.content for m in provider.calls[1]["messages"])
    stored = await MessageRepo(db).recent(private_msg("").chat, 10)
    assert [m.text for m in stored if m.role == "assistant"] == ["already sent", "reply to the addition"]


async def test_skip_does_not_charge_actual_reply(harness, transport):
    _, make, send = harness
    advisor = RecordingAdvisor()
    service, provider = make(FakeProvider([ok("(skip)")]), advisor=advisor, merge_quiet_s=0)
    await send(service, private_msg("that's it for now", "1"))
    assert len(provider.calls) == len(advisor.assessed) == 1
    assert advisor.sent == [] and transport.sent == []


async def test_restored_deferred_turn_does_not_reapply_original_emotion(harness, transport):
    clock, make, send = harness
    original_advisor = Defers()
    first, _ = make(advisor=original_advisor, merge_quiet_s=0)
    msg = private_msg("what you said just now hurt me", "1")
    send(first, msg)
    await until(lambda: bool(first._turns.due) and bool(clock.waiters))
    assert original_advisor.seen == [msg.text]
    clock.advance(40)
    await first.close()
    restored_advisor = Defers()
    restored, provider = make(advisor=restored_advisor, merge_quiet_s=0)
    await restored.start()
    await until(lambda: bool(clock.waiters))
    clock.advance(80)
    await finished(restored)
    assert len(provider.calls) == len(transport.sent) == 1
    assert restored_advisor.seen == []
    assert len(restored_advisor.sent) == 1


async def test_failed_first_send_preserves_input_until_new_message_without_interaction_charge(db, harness, transport):
    _, make, send = harness
    advisor = RecordingAdvisor()
    service, provider = make(FakeProvider([ok("a reply that was not sent"), ok("a later reply")]),
                             advisor=advisor, merge_quiet_s=0)
    transport.fail = True
    with pytest.raises(TransportError):
        await send(service, private_msg("the words that hurt", "1"))
    assert len(service._turns.pending["fake:private:1001"]) == 1
    assert advisor.sent == [] and transport.sent == []
    assert len(provider.calls) == 1  # no endless automatic retries
    transport.fail = False
    await send(service, private_msg("did you see it", "2"))
    assert [m.text for m in transport.sent] == ["a later reply"]
    assert len(advisor.sent) == 1
    assert not service._turns.pending["fake:private:1001"]
    assert provider.calls[1]["messages"][-1].content.startswith("the words that hurt\ndid you see it")
    rows = await MessageRepo(db).recent(private_msg("").chat, 10)
    assert [m.text for m in rows] == ["the words that hurt", "did you see it", "a later reply"]
    # Known limit: appraisals are not deduplicated in the database, so a retry triggered by a new message appraises the old words again.
    # A sent reply counts as one interaction only; deduplicating emotional events across failures is left open.
    assert [m.text for m in advisor.assessed] == ["the words that hurt", "the words that hurt\ndid you see it"]
