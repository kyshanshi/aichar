import asyncio
import random
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aichar.character import PromptBuilder, clean_reply, load_persona, split_reply
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig
from aichar.core.events import ReplySent
from aichar.event_bus import EventBus
from aichar.llm_router import LLMError
from aichar.storage import LLMCallRepo, MessageRepo

from .conftest import TZ, FakeProvider, group_msg, make_router, ok, private_msg

PERSONA = load_persona(Path(__file__).resolve().parents[1] / "config" / "persona.example.yaml")


def make_service(db, clock, transport, provider, **cfg):
    bus = EventBus()
    persona = cfg.pop("persona", PERSONA)
    owner_ids = cfg.pop("owner_ids", {})
    conf = ConversationConfig(**{"reply_delay_min_s": 1.0, "reply_delay_max_s": 3.0, **cfg})
    svc = ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(persona, conf.max_reply_chars, owner_ids), clock=clock, config=conf, rng=random.Random(0),
    )
    return bus, svc


async def test_private_message_gets_reply_and_both_sides_are_stored(db, clock, transport):
    provider = FakeProvider([ok("yeah I'm here, sup")])
    bus, _ = make_service(db, clock, transport, provider)
    replies: list[ReplySent] = []

    async def on_reply(e):
        replies.append(e)

    bus.subscribe(ReplySent, on_reply)
    msg = private_msg("you there?")
    await bus.publish(msg)

    assert [m.text for m in transport.sent] == ["yeah I'm here, sup"]
    assert transport.sent[0].chat == msg.chat
    stored = await MessageRepo(db).recent(msg.chat, 10)
    assert [(m.role, m.text) for m in stored] == [("user", "you there?"), ("assistant", "yeah I'm here, sup")]
    assert replies and replies[0].in_reply_to == "1"
    # human-like delay: first a pause of 1 to 3 seconds, then "typing" by length (18 characters at 18 per second = 1 second)
    assert len(clock.slept) == 3 and clock.slept[0] == 3.0
    assert 1.0 <= clock.slept[1] <= 3.0 and clock.slept[2] == pytest.approx(1.0)
    assert (await LLMCallRepo(db).summary()).calls == 1


async def test_prompt_layout_keeps_stable_part_first(db, clock, transport):
    provider = FakeProvider([ok("first line"), ok("second line")])
    bus, _ = make_service(db, clock, transport, provider)
    await bus.publish(private_msg("I'm Robin", msg_id="1"))
    await bus.publish(private_msg("what did I just say my name was?", msg_id="2", at=datetime(2026, 11, 15, 21, 5, tzinfo=TZ)))

    first, second = (c["messages"] for c in provider.calls)
    system = second[0]
    assert system.role == "system"
    assert PERSONA.name in system.content and "Waffles" in system.content  # the whole persona is included
    # nothing that changes (time, who is talking) may be in the system prompt, or the cache would miss every time
    assert first[0].content == system.content
    assert "2026" not in system.content and "Robin" not in system.content
    # history stays as it was; only the end of the last message has [Current situation]
    assert [(m.role, m.content) for m in second[1:-1]] == [("user", "I'm Robin"), ("assistant", "first line")]
    last = second[-1].content
    assert last.startswith("what did I just say my name was?\n\n[Current situation]")
    assert "Sunday 2026-11-15" in last and "direct chat" in last and "Robin" in last


async def test_owner_is_recognised(db, clock, transport):
    persona = PERSONA.model_copy(update={"owner_title": "Boss"})
    provider = FakeProvider([ok("mm")])
    bus, _ = make_service(db, clock, transport, provider, persona=persona, owner_ids={"fake": "1001"},
                          groups={"9001": {"watch": True}})
    await bus.publish(private_msg("you there?", msg_id="1", sender="1001"))       # the owner in private
    await bus.publish(private_msg("you there?", msg_id="2", sender="2002"))       # someone else in private
    await bus.publish(group_msg("come out", mentioned=True, msg_id="3"))        # someone else mentions it in a group
    owner, other, group = (c["messages"][-1].content for c in provider.calls)
    assert "Talking to: Boss" in owner
    assert "(not Boss)" in other
    assert group.startswith("Walt: come out") and "(not Boss)" in group and "group chat" in group
    assert all(c["messages"][0].content == provider.calls[0]["messages"][0].content for c in provider.calls)


async def test_reply_is_split_into_separate_messages(db, clock, transport):
    provider = FakeProvider([ok("ah\nI just woke up\nwhat did you say\ntell me again")])
    bus, _ = make_service(db, clock, transport, provider)
    msg = private_msg("you there?")
    await bus.publish(msg)
    assert [m.text for m in transport.sent] == ["ah", "I just woke up", "what did you say tell me again"]  # three at most, the rest joins the last one
    stored = await MessageRepo(db).recent(msg.chat, 10)
    assert stored[-1].text == "ah\nI just woke up\nwhat did you say tell me again"  # stored as one reply


async def test_typing_delay_is_capped_and_can_be_disabled(db, clock, transport):
    provider = FakeProvider([ok("x" * 200)])
    bus, _ = make_service(db, clock, transport, provider, reply_delay_min_s=0, reply_delay_max_s=0)
    await bus.publish(private_msg("tell me something long", msg_id="1"))
    assert clock.slept == [3.0, 0, 8.0]  # 3 seconds of waiting for more messages; typing 200 characters is capped at 8 seconds

    clock.slept.clear()
    bus2, _ = make_service(db, clock, transport, provider, reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0)
    await bus2.publish(private_msg("once more", msg_id="2", sender="1003"))
    assert clock.slept == [3.0, 0]


async def test_partial_send_records_only_what_went_out(db, clock, transport):
    class FlakyTransport(type(transport)):
        async def send(self, message):
            if len(self.sent) >= 1:
                from aichar.transport.base import TransportError
                raise TransportError("the second message cannot be sent")
            self.sent.append(message)

    flaky = FlakyTransport()
    provider = FakeProvider([ok("first one\nsecond one")])
    bus, _ = make_service(db, clock, flaky, provider)
    msg = private_msg("you there?")
    await bus.publish(msg)
    assert (await MessageRepo(db).recent(msg.chat, 10))[-1].text == "first one"


async def test_history_is_bounded(db, clock, transport):
    provider = FakeProvider([ok("mm")])
    bus, _ = make_service(db, clock, transport, provider, history_turns=4)
    for i in range(10):
        await bus.publish(private_msg(f"message {i}", msg_id=str(i), at=datetime(2026, 11, 15, 21, 0, tzinfo=TZ) + timedelta(minutes=i)))
    last = provider.calls[-1]["messages"]
    assert len(last) == 1 + 4 + 1  # system + the last 4 of the history + this one, does not grow with the history


async def test_group_without_permission_is_ignored_even_when_mentioned(db, clock, transport):
    provider = FakeProvider([ok()])
    bus, _ = make_service(db, clock, transport, provider)  # no groups configured
    msg = group_msg("come and chat", mentioned=True)
    await bus.publish(msg)
    assert transport.sent == [] and provider.calls == []
    assert await MessageRepo(db).recent(msg.chat, 10) == []


async def test_watched_group_replies_only_when_mentioned(db, clock, transport):
    provider = FakeProvider([ok("what do you want")])
    bus, _ = make_service(db, clock, transport, provider, groups={"9001": {"watch": True}})
    quiet = group_msg("what's for dinner", mentioned=False, msg_id="1")
    await bus.publish(quiet)
    assert transport.sent == [] and provider.calls == []

    await bus.publish(group_msg("come and chat", mentioned=True, msg_id="2"))
    assert [m.text for m in transport.sent] == ["what do you want"]
    assert transport.sent[0].chat.chat_type == "group"
    last = provider.calls[0]["messages"][-1].content
    # allowed to read the group: the earlier message not meant for it is in the context too, and in a group it says who spoke
    assert last.startswith("Walt: what's for dinner\nWalt: come and chat\n\n[Current situation]") and "group chat" in last
    stored = await MessageRepo(db).recent(quiet.chat, 10)
    assert [m.text for m in stored] == ["what's for dinner", "come and chat", "what do you want"]
    # no permission in other groups, still ignored
    await bus.publish(group_msg("calling you as well", mentioned=True, msg_id="3", group="9002"))
    assert len(transport.sent) == 1


def test_interject_without_watch_is_rejected():
    with pytest.raises(ValueError, match="also needs watch: true"):
        ConversationConfig(groups={"1": {"interject": True}})
    ConversationConfig(groups={"1": {"watch": True, "interject": True}})  # having both is fine


async def test_duplicate_inbound_is_processed_once(db, clock, transport):
    provider = FakeProvider([ok("got it")])
    bus, _ = make_service(db, clock, transport, provider)
    await bus.publish(private_msg("hi", msg_id="7"))
    await bus.publish(private_msg("hi", msg_id="7"))  # delivered twice after the transport reconnected
    assert len(transport.sent) == 1 and len(provider.calls) == 1


async def test_llm_failure_means_silence_not_error_text(db, clock, transport):
    provider = FakeProvider([LLMError("503", retryable=True)])
    bus, _ = make_service(db, clock, transport, provider)
    msg = private_msg("you there?")
    await bus.publish(msg)
    assert transport.sent == []  # the error is not sent to them
    assert [(m.role) for m in await MessageRepo(db).recent(msg.chat, 10)] == ["user"]  # what they said is still recorded


async def test_send_failure_does_not_record_a_reply_that_never_arrived(db, clock, transport):
    transport.fail = True
    provider = FakeProvider([ok("this one cannot be sent")])
    bus, _ = make_service(db, clock, transport, provider)
    msg = private_msg("you there?")
    await bus.publish(msg)
    assert [m.role for m in await MessageRepo(db).recent(msg.chat, 10)] == ["user"]


async def test_same_chat_is_serialized(db, clock, transport):
    order: list[str] = []

    class SlowProvider(FakeProvider):
        async def complete(self, **kw):
            text = kw["messages"][-1].content
            order.append(f"start:{text}")
            await asyncio.sleep(0.02)
            order.append(f"end:{text}")
            return ok(f"re: {text}")

    bus, _ = make_service(db, clock, transport, SlowProvider([ok()]), reply_delay_min_s=0, reply_delay_max_s=0)
    await asyncio.gather(bus.publish(private_msg("A", msg_id="1")), bus.publish(private_msg("B", msg_id="2")))
    assert order[0].startswith("start:") and order[1].startswith("end:")  # the second starts only after the first is done
    assert len(transport.sent) == 2


@pytest.mark.parametrize("raw,expected", [
    ("Finn: sure", "sure"),
    ("“sure”", "sure"),
    ("<think>let me see</think>sure", "sure"),
    ("  sure\n", "sure"),
])
def test_clean_reply(raw, expected):
    assert clean_reply(raw, "Finn", 400) == expected


def test_clean_reply_truncates_at_sentence_end():
    text = "One sentence is over. " * 10
    out = clean_reply(text, "Finn", 30)
    assert len(out) <= 30 and out.endswith(".")


def test_clean_reply_removes_echoed_situation_block():
    assert clean_reply("here\n\n[Current situation] Time: 2026-11-15 | direct chat", "Finn", 400) == "here"


def test_split_reply():
    assert split_reply("one message", 3) == ["one message"]
    assert split_reply("a\n\n b \n", 3) == ["a", "b"]
    assert split_reply("\n", 3) == []


async def test_private_from_non_friend_is_ignored_by_default(db, clock, transport):
    import dataclasses

    provider = FakeProvider([ok("hello")])
    stranger = dataclasses.replace(private_msg("you there?", msg_id="1", sender="3003"), sender_is_friend=False)
    bus, _ = make_service(db, clock, transport, provider)
    await bus.publish(stranger)
    assert transport.sent == [] and provider.calls == []
    assert await MessageRepo(db).recent(stranger.chat, 10) == []  # no answer and nothing stored

    bus2, _ = make_service(db, clock, transport, provider, private_reply="everyone")
    await bus2.publish(stranger)
    assert [m.text for m in transport.sent] == ["hello"]


def test_clean_reply_cuts_leaked_planning():
    """When the model leaks its planning into the reply, everything from that line on is cut; ordinary sentences stay."""
    from aichar.character.prompt import clean_reply
    leak = "oh right I mixed that up\nso there's still time to read tonight\nLet me draft: oh right, good luck tomorrow then. Actually, \"good luck tomorrow\" is nice"
    assert clean_reply(leak, "Finn", 500) == "oh right I mixed that up\nso there's still time to read tonight"
    for ok in ("listening to Never Gonna Give You Up", "OK give me five minutes", "let me think, maybe Bad Apple"):
        assert clean_reply(ok, "Finn", 500) == ok


def test_review_drops_repeat_claims_without_earlier_line():
    """Rules 1 to 6 must quote earlier words exactly; what is not in the chat log is void."""
    from aichar.conversation.review import drop_unproven
    earlier = "10:24 Finn: nice, you got all three done\n10:26 Finn: had breakfast already, making coffee now, too early for lunch"
    ps = [{"rule": "5", "where": "my coffee is ready", "fix": "delete", "before": "making coffee now"},
          {"rule": "5", "where": "noodles over here", "fix": "delete", "before": "I'm having noodles"},
          {"rule": "6", "where": "go to bed early", "fix": "delete", "before": ""},
          {"rule": "15", "where": "finished the drawing", "fix": "delete", "before": ""}]
    keep, dropped = drop_unproven(ps, earlier)
    assert [p["where"] for p in keep] == ["my coffee is ready", "finished the drawing"]
    assert len(dropped) == 2


def test_review_repeat_rule5_only_recent_own_and_fuzzy_quote():
    from aichar.conversation.review import drop_unproven
    earlier = "09:00 Finn: I'm on the sofa watching clips too\n10:24 Finn: nice, you got all three done\n10:26 Finn: making coffee now, too early for lunch"
    own = ["I'm on the sofa watching clips too", "nice, you got all three done", "making coffee now, too early for lunch"]
    p_old = {"rule": "5", "where": "x", "fix": "delete", "before": "I'm on the sofa watching clips too"}  # the first of the three
    p_far = {"rule": "5", "where": "x", "fix": "delete", "before": "I'm on the sofa watching clips too"}
    keep, _ = drop_unproven([p_old], earlier, own)
    assert keep  # within the last 3 messages
    keep, drop = drop_unproven([p_far], earlier, own[1:] + ["something else", "something else 2"])
    assert drop  # not within the last 3 messages
    fuzzy = {"rule": "1", "where": "x", "fix": "delete", "before": "10:26 Finn: making coffee, too early for lunch"}
    assert drop_unproven([fuzzy], earlier, own)[0]  # a prefix and a word or two of difference still count
