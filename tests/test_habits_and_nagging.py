"""The basics are always included; memories must not work like a to-do list (follow-ups can be switched off, the character's
own nagging is not stored)."""
import json
from datetime import timedelta

from aichar.storage import MemoryRepo

from .conftest import FakeProvider, ok
from .test_memory import T0, add_memory, make_memory, owner, store


async def test_basics_are_always_there(db, clock):
    chat = owner("x").chat
    await add_memory(db, chat, "Cap says they live in a shared flat", kind="fact", importance=0.4, at=T0 - timedelta(days=2))
    await add_memory(db, chat, "Cap plays Catan", kind="fact", importance=0.4)
    mem = make_memory(db, clock, FakeProvider([]))
    text = await mem.recall(owner("what should I have for dinner", 2), [])  # a topic that has nothing to do with the flat
    assert "[The basics you know about Cap]\n- Cap says they live in a shared flat" in text
    assert text.count("live in a shared flat") == 1 and "Catan" not in text  # not listed twice; anything that is not basic still depends on the topic


async def test_follow_ups_can_be_switched_off(db, clock):
    chat = owner("x").chat
    mid = await add_memory(db, chat, "Cap has a training on November 15", kind="event", importance=0.6)
    await MemoryRepo(db).refresh(mid, importance=0.6, created_at=None, source_to_id=1, due_on="2026-11-15")
    on = make_memory(db, clock, FakeProvider([]))
    off = make_memory(db, clock, FakeProvider([]), followups=False)
    assert "[Dates coming up]" in await on.recall(owner("you there?", 2), [])
    assert "[Dates coming up]" not in await off.recall(owner("you there?", 3), [])  # the event is still remembered, there is just no prompt to ask about it


async def test_his_nagging_is_not_kept_as_a_fact(db, clock):
    chat = owner("x").chat
    items = [{"line": 1, "about": "Cap", "kind": "fact", "text": "Finn told Cap to go to bed early tonight and not to stay up again", "importance": 0.4, "sure": True},
             {"line": 1, "about": "Cap", "kind": "fact", "text": "Cap says they will stay up tonight to finish homework", "importance": 0.5, "sure": True}]
    provider = FakeProvider([ok(json.dumps({"summary": "", "items": items}, ensure_ascii=False))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("staying up tonight to finish homework", 1))
    await mem.consolidate(chat)
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Cap says they will stay up tonight to finish homework"]

