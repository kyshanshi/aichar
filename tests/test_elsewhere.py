"""The character remembers what was just said in other chats; in a group, the person it is talking with does not have to mention it again.
Something said in the group a minute ago must not get an "I didn't see that" in direct chat."""
import dataclasses
import random
from datetime import timedelta

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig
from aichar.core.events import ChatRef
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo

from .conftest import FakeProvider, group_msg, make_router, ok, private_msg
from .test_interject import BOTH, PERSONA, Wants
from .test_memory import OWNER, T0, make_memory, owner, store

GROUP = ChatRef("fake", "group", "9001")


def in_group(text, i, at, sender=OWNER, name="NightFerry"):
    m = private_msg(text, msg_id=f"g{i}", sender=sender, at=at)
    return dataclasses.replace(m, chat=GROUP, sender_name=name)


async def test_he_knows_what_just_happened_in_the_group_when_owner_asks_privately(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    t = T0 - timedelta(minutes=2)
    await store(db, in_group("Puffbirds has arrived", 1, t))
    await store(db, in_group("x", 2, t), role="assistant", text="what's Puffbirds")
    await store(db, in_group("it's a board game", 3, t + timedelta(seconds=5)))
    text = await mem.recall(owner("did you see it? the thing I posted in the other group"), [])
    assert "[Chats just now, elsewhere]" in text and "in a group" in text
    assert "Cap “Puffbirds has arrived”" in text and "You “what's Puffbirds”" in text and "Cap “it's a board game”" in text
    # no longer "just now" after three hours
    clock.advance(hours=4)
    assert "[Chats just now, elsewhere]" not in await mem.recall(owner("you there?", 2, at=clock.utcnow()), [])


async def test_asking_about_the_group_brings_up_groups_he_talked_in(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    t = T0 - timedelta(minutes=10)
    await store(db, in_group("anyone up for a game tonight", 1, t, sender="1002", name="Walt"))
    await store(db, in_group("x", 2, t, sender="1002", name="Walt"), role="assistant", text="I don't know how to play")
    assert "[Chats just now, elsewhere]" not in await mem.recall(owner("you there?"), [])  # the owner did not speak there and does not ask about the group: left out
    text = await mem.recall(owner("what did you talk about in the group just now", 2), [])
    assert "Walt “anyone up for a game tonight”" in text and "You “I don't know how to play”" in text


async def test_someone_he_is_talking_with_in_a_group_does_not_need_to_at_him(db, clock, transport):
    provider = FakeProvider([ok("what's Puffbirds"), ok("never played it")])
    adv = Wants(False)  # the emotion engine does not want to interject: only replies when called or already talking
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              groups=BOTH)
    conv = ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": "1001"}), clock=clock, config=conf,
        rng=random.Random(0), advisor=adv)
    await bus.publish(group_msg("Finn Puffbirds has arrived", mentioned=True))
    assert [m.text for m in transport.sent] == ["what's Puffbirds"]
    follow = dataclasses.replace(group_msg("it's a board game, did you know", mentioned=False, msg_id="2"), sent_at=clock.utcnow())
    assert conv.mode_for(follow) == "reply"  # the same person goes on: they are talking to the character
    other = dataclasses.replace(follow, sender_id="1003", sender_name="Ruby")
    assert conv.mode_for(other) == "consider"  # someone else speaks: still counts as interjecting
    await bus.publish(follow)
    assert [m.text for m in transport.sent] == ["what's Puffbirds", "never played it"]
    clock.advance(seconds=200)
    assert conv.mode_for(follow) == "consider"  # more than three minutes later: the thread is broken
