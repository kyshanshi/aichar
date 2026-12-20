"""Groups the character only watches: only the parts around its own messages are remembered.
A busy group where it never speaks leaves no memories; where it did speak, the context around that is kept."""
import dataclasses
import json
from datetime import timedelta

from aichar.core.config import MemoryConfig
from aichar.memory import MemoryService
from aichar.storage import MemoryRepo, MessageRepo, StateRepo

from .conftest import FakeProvider, group_msg, ok
from .test_memory import OWNER, T0, router_with, store

QUIET = "9001"


def make(db, clock, provider, quiet=frozenset({QUIET}), **cfg):
    return MemoryService(
        messages=MessageRepo(db), memories=MemoryRepo(db), state=StateRepo(db), router=router_with(db, clock, provider),
        clock=clock, config=MemoryConfig(enabled=True, min_batch=1, **cfg), persona_name="Finn",
        owner_ids={"fake": OWNER}, owner_title="Cap", quiet_groups=quiet,
    )


def reply(summary="chatted a bit in the group"):
    return ok(json.dumps({"summary": summary, "topics": [], "items": []}, ensure_ascii=False))


async def chatter(db, n, start=0, group=QUIET):
    for i in range(start, start + n):
        m = dataclasses.replace(group_msg(f"group chatter number {i};", mentioned=False, msg_id=str(i), group=group),
                                sent_at=T0 + timedelta(seconds=i))
        await store(db, m)


async def he_says(db, text, i, group=QUIET):
    m = dataclasses.replace(group_msg("x", mentioned=False, msg_id=f"me{i}", group=group), sent_at=T0 + timedelta(seconds=i))
    await store(db, m, role="assistant", text=text)


async def test_quiet_group_where_he_never_spoke_is_not_remembered_and_costs_nothing(db, clock):
    provider = FakeProvider([reply()])
    mem = make(db, clock, provider)
    await chatter(db, 40)
    chat = group_msg("x", mentioned=False, group=QUIET).chat
    assert await mem.consolidate(chat) == 0
    assert provider.calls == []  # no model call
    assert await MemoryRepo(db).list_all() == []
    # the pointer still moves on, so this batch is not looked at again
    await chatter(db, 3, start=40)
    assert await mem.consolidate(chat) == 0 and provider.calls == []


async def test_only_the_context_around_his_words_goes_to_the_model(db, clock):
    provider = FakeProvider([reply("someone asked Finn about hiking this weekend and Finn said yes")])
    mem = make(db, clock, provider, quiet_before=3, quiet_after=2, consolidate_every=24)
    await chatter(db, 10)                       # 0..9
    await he_says(db, "sure, count me in for hiking this weekend", 10)
    await chatter(db, 10, start=11)             # 11..20
    chat = group_msg("x", mentioned=False, group=QUIET).chat
    await mem.consolidate(chat)
    prompt = provider.calls[0]["messages"][0].content
    assert "count me in for hiking this weekend" in prompt
    assert all(f"number {i};" in prompt for i in (7, 8, 9, 11, 12))      # 3 before, 2 after
    assert not any(f"number {i};" in prompt for i in (0, 5, 6, 13, 20))  # the rest is left out
    assert [m.kind for m in await MemoryRepo(db).list_all()] == ["episode"]


async def test_group_where_he_can_join_in_is_remembered_as_before(db, clock):
    provider = FakeProvider([reply("people are chatting in the group")])
    mem = make(db, clock, provider)
    await chatter(db, 5, group="9002")  # not on the watch-only list (it may interject in this group)
    await mem.consolidate(group_msg("x", mentioned=False, group="9002").chat)
    assert len(provider.calls) == 1 and "number 0;" in provider.calls[0]["messages"][0].content


async def test_his_words_at_the_end_of_a_batch_still_get_what_came_after(db, clock):
    provider = FakeProvider([reply("first part"), reply("second part")])
    mem = make(db, clock, provider, quiet_before=2, quiet_after=3, consolidate_every=3)  # at most 6 messages per batch
    await chatter(db, 5)                    # 0..4
    await he_says(db, "yeah I think so too", 5)        # last message of the first batch
    await chatter(db, 6, start=6)           # 6..11: the second batch
    chat = group_msg("x", mentioned=False, group=QUIET).chat
    await mem.consolidate(chat)
    await mem.consolidate(chat)
    second = provider.calls[1]["messages"][0].content
    assert "yeah I think so too" in second and all(f"number {i};" in second for i in (6, 7, 8))
    assert "number 9;" not in second


async def test_quiet_group_talk_he_did_not_join_is_not_his_recent_experience(db, clock):
    from .test_memory import owner
    mem = make(db, clock, FakeProvider([reply()]), share_across_chats=True)
    t = clock.utcnow() - timedelta(minutes=10)
    m = dataclasses.replace(group_msg("who's up for curry tonight", mentioned=False, group=QUIET), sender_id=OWNER, sent_at=t)
    await store(db, m)
    assert "curry" not in await mem.recall(owner("did you see what they said in the group", at=clock.utcnow()), [])
    await he_says(db, "me, count me in for curry", 0)
    await MessageRepo(db).add(m.chat, role="assistant", sender_id="self", sender_name="Finn", text="me, count me in for curry",
                              segments=(), platform_msg_id="", created_at=t + timedelta(minutes=1))
    assert "curry" in await mem.recall(owner("did you see what they said in the group", at=clock.utcnow()), [])
