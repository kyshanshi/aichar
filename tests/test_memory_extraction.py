"""Memories: only certain things are recorded, they carry the time of the original message, and keywords take part in the search."""
import json
from datetime import timedelta

from aichar.storage import MemoryRepo

from .test_memory import T0, add_memory, make_memory, owner, store
from .conftest import FakeProvider, ok


def items(*rows) -> str:
    return json.dumps(list(rows), ensure_ascii=False)


async def test_unsure_items_are_not_recorded(db, clock):
    raw = items(
        {"line": 1, "about": "Cap", "kind": "fact", "text": "Cap can't eat spicy food at all", "importance": 0.6, "sure": True, "keywords": []},
        {"line": 2, "about": "Cap", "kind": "fact", "text": "Cap might not like cilantro", "importance": 0.5, "sure": False, "keywords": []},
    )
    mem = make_memory(db, clock, FakeProvider([ok(raw)]), consolidate_every=1)
    await store(db, owner("I can't eat spicy food at all", 1))
    await mem.after_message(owner("x").chat)
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Cap can't eat spicy food at all"]


async def test_prompt_tells_model_to_record_only_confirmed_things(db, clock):
    provider = FakeProvider([ok("[]")])
    mem = make_memory(db, clock, provider, consolidate_every=1)
    await store(db, owner("you there?", 1))
    await mem.after_message(owner("x").chat)
    prompt = provider.calls[0]["messages"][0].content
    assert "Only record what is certain" in prompt and "guesses" in prompt and "sure" in prompt and "keywords" in prompt
    assert "#1 [11-15 21:00] Cap: you there?" in prompt  # every line has a number so that the model can point at its evidence


async def test_memory_date_is_when_it_was_said_not_end_of_batch(db, clock):
    raw = items({"line": 1, "about": "Cap", "kind": "event", "text": "Cap is going to Oslo for work", "importance": 0.6, "sure": True})
    mem = make_memory(db, clock, FakeProvider([ok(raw)]), consolidate_every=3)
    await store(db, owner("I'm going to Oslo for work", 1, at=T0))
    await store(db, owner("so tired today", 2, at=T0 + timedelta(days=2)))
    await store(db, owner("off to sleep", 3, at=T0 + timedelta(days=4)))
    await mem.after_message(owner("x").chat)
    (m,) = await MemoryRepo(db).list_all()
    assert m.created_at == T0  # the time of line 1, not of the last message four days later


async def test_bad_line_number_falls_back_to_last_message(db, clock):
    raw = items({"line": 99, "about": "", "kind": "event", "text": "Cap is going to Oslo for work", "importance": 0.6})
    mem = make_memory(db, clock, FakeProvider([ok(raw)]), consolidate_every=2)
    await store(db, owner("I'm going to Oslo for work", 1, at=T0))
    await store(db, owner("off to sleep", 2, at=T0 + timedelta(hours=1)))
    await mem.after_message(owner("x").chat)
    assert (await MemoryRepo(db).list_all())[0].created_at == T0 + timedelta(hours=1)


async def test_keywords_let_synonyms_match(db, clock):
    raw = items({"line": 1, "about": "Cap", "kind": "event", "text": "Cap is moving next week", "importance": 0.4, "sure": True,
                 "keywords": ["new apartment", "new place", "relocating"]})
    mem = make_memory(db, clock, FakeProvider([ok(raw)]), consolidate_every=1)
    await store(db, owner("I'm moving next week", 1))
    await mem.after_message(owner("x").chat)
    (m,) = await MemoryRepo(db).list_all()
    assert m.keywords == "new apartment new place relocating"
    # "new apartment" and "moving" share no word; only the keywords connect them
    assert "Cap is moving next week" in await mem.recall(owner("how's the new apartment coming along"), [])


async def test_without_keywords_synonym_would_not_match(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await add_memory(db, owner("x").chat, "Cap is moving next week", importance=0.4)
    assert await mem.recall(owner("how's the new apartment coming along"), []) == ""


async def test_his_own_statements_are_kept_as_self_facts_and_promises_stay_in_the_chat(db, clock):
    raw = items(
        {"line": 1, "about": "Finn", "kind": "fact", "text": "Finn can eat spicy food but does not go looking for it", "importance": 0.4, "sure": True},
        {"line": 1, "about": "Finn", "kind": "event", "text": "Finn promised to go hiking with Cap at the weekend", "importance": 0.7, "sure": True},
        {"line": 1, "about": "Cap", "kind": "fact", "text": "Cap can't eat spicy food at all", "importance": 0.6, "sure": True},
    )
    mem = make_memory(db, clock, FakeProvider([ok(raw)]), consolidate_every=1)
    await store(db, owner("do you eat spicy food? come hiking with me at the weekend", 1))
    await mem.after_message(owner("x").chat)
    # what it says about itself is stored too (as its own kind, recalled in every chat), so that its story stays the same
    kinds = {m.text: (m.kind, m.scope) for m in await MemoryRepo(db).list_all()}
    assert kinds == {
        "Finn can eat spicy food but does not go looking for it": ("self", "self"),
        "Finn promised to go hiking with Cap at the weekend": ("event", owner("x").chat.key),
        "Cap can't eat spicy food at all": ("fact", owner("x").chat.key),
    }


async def test_prompt_asks_for_absolute_dates(db, clock):
    provider = FakeProvider([ok("[]")])
    mem = make_memory(db, clock, provider, consolidate_every=1)
    await store(db, owner("I have a work trip on the 12th of next month", 1))
    await mem.after_message(owner("x").chat)
    assert "relative times" in provider.calls[0]["messages"][0].content
