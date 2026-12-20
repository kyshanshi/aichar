"""Older summaries carry what happened later with the same matter.
Recalling "told Cap to finish the report" must also bring up "the report is finished", or the character would urge them again."""
from datetime import timedelta

from aichar.storage import MemoryRepo

from .conftest import FakeProvider
from .test_memory import T0, make_memory, owner


async def add(db, kind, text, hours):
    return await MemoryRepo(db).add(kind=kind, text=text, importance=0.5, scope=owner("x").chat.key, subject_id="",
                                    subject_name="Cap", source_from_id=1, source_to_id=1,
                                    created_at=T0 + timedelta(hours=hours))


async def test_old_episode_carries_what_happened_later(db, clock):
    old = await add(db, "episode", "Cap said they have to write the research report this afternoon; Finn went to eat and told Cap to hurry up with it.", 0)
    await add(db, "fact", "Cap said the report was finished long ago", 4)
    await add(db, "fact", "Cap said they want noodles tonight", 5)  # nothing in common: not attached
    for i in range(4):  # makes a word that is everywhere, such as the owner's name, a common word
        await add(db, "event", f"Cap said little thing number {i} is all sorted today", 6 + i)
    mem = make_memory(db, clock, FakeProvider([]))
    shown = [it for it in await MemoryRepo(db).list_all() if it.kind == "episode"]
    news = await mem._later_news(owner("x").chat.key, shown)
    assert list(news) == [old] and "the report was finished long ago" in news[old] and news[old].startswith(" (later, ")


async def test_shared_common_word_alone_is_not_the_same_thing(db, clock):
    await add(db, "episode", "Cap said they are going to the library this afternoon, Finn told them not to be late.", 0)
    await add(db, "fact", "Cap said the report was finished long ago", 4)  # only the owner's name in common
    mem = make_memory(db, clock, FakeProvider([]))
    shown = [it for it in await MemoryRepo(db).list_all() if it.kind == "episode"]
    assert await mem._later_news(owner("x").chat.key, shown) == {}


async def test_news_must_be_newer_and_show_in_recall(db, clock):
    await add(db, "fact", "Cap said the report was finished long ago", 0)  # older than the summary, so not "later"
    await add(db, "episode", "Finn went to eat and told Cap to hurry up with the report.", 1)
    mem = make_memory(db, clock, FakeProvider([]), episode_recent=3)
    clock.advance(hours=3)
    text = await mem.recall(owner("have you eaten", 2, at=clock.utcnow()), [])
    assert "told Cap to hurry up with the report." in text and "(later," not in text
    await add(db, "event", "Cap's research report is finished now (just the one)", 2)
    text = await mem.recall(owner("have you eaten", 3, at=clock.utcnow()), [])
    assert "told Cap to hurry up with the report. (later, " in text and "Cap's research report is finished now" in text
