"""Summaries leave out the character's nagging; the latest state is kept per topic and rewritten for the same matter; recall brings the latest state of a topic."""
import json
from datetime import timedelta

from aichar.storage import MemoryRepo

from .conftest import FakeProvider, ok
from .test_memory import T0, make_memory, owner, store


def out(summary, threads, items=()):
    return json.dumps({"summary": summary, "topics": [], "items": list(items), "threads": threads}, ensure_ascii=False)


# ------------------------------------------------------------------ 1. no nagging
def test_his_nagging_is_dropped_from_summaries(db, clock):
    mem = make_memory(db, clock, FakeProvider([]))
    names = {"Cap"}
    assert mem.scrub_summary("Cap said the survey report has to be written this afternoon, Finn urged Cap not to leave it until late.", names) == "Cap said the survey report has to be written this afternoon."
    assert mem.scrub_summary("Cap finally said that's it for now, Finn went to dinner and reminded Cap to hurry with the report.", names) == "Cap finally said that's it for now."
    assert (mem.scrub_summary("Finn promised to buy groceries by the river later, and also urged Cap to eat properly; Cap said it is only coffee they do not drink.", names)
            == "Finn promised to buy groceries by the river later; Cap said it is only coffee they do not drink.")
    assert mem.scrub_summary("Cap told Finn to go to bed early, Finn agreed.", names) == "Cap told Finn to go to bed early, Finn agreed."  # what others say stays
    assert (mem.scrub_summary("Cap said the rice plate was greasy, told Finn not to eat too much; Finn said they cooked noodles.", names)
            == "Cap said the rice plate was greasy, told Finn not to eat too much; Finn said they cooked noodles.")  # "told" without a name still belongs to the owner
    assert mem.scrub_summary("Finn said it is noted, and pointed out that these only show the city.", names) == "Finn said it is noted, and pointed out that these only show the city."


# ------------------------------------------------------------------ 2. recorded per topic, rewritten for the same matter
async def test_threads_are_created_then_rewritten_with_the_latest_state(db, clock):
    chat = owner("x").chat
    provider = FakeProvider([
        ok(out("Cap said the survey report has to be written this afternoon.", [{"topic": "survey report", "state": "Cap said the survey report has to be written this afternoon and there is a training tomorrow", "same": 0,
                                       "keywords": ["report"]}])),
        ok(out("Cap said the report was finished long ago.", [{"topic": "report", "state": "Cap said the survey report was finished long ago", "same": 2}])),
    ])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("I have to write the survey report this afternoon", 1))
    await mem.consolidate(chat)
    first = [m for m in await MemoryRepo(db).list_all() if m.kind == "thread"]
    assert [(m.id, m.text) for m in first] == [(2, "survey report: Cap said the survey report has to be written this afternoon and there is a training tomorrow.")]  # number 1 is the summary
    await store(db, owner("finished it ages ago", 2, at=T0 + timedelta(hours=4)))
    await mem.consolidate(chat)
    prompt = provider.calls[1]["messages"][0].content
    assert "Topics from earlier chats" in prompt and "2. survey report: Cap said the survey report has to be written this afternoon" in prompt
    threads = [m for m in await MemoryRepo(db).list_all() if m.kind == "thread"]
    assert [(m.id, m.text) for m in threads] == [(2, "report: Cap said the survey report was finished long ago.")]  # rewritten by number, nothing added
    assert "report" in threads[0].keywords


async def test_same_topic_name_is_merged_even_without_the_number(db, clock):
    chat = owner("x").chat
    provider = FakeProvider([ok(out("Cap said dinner is noodles.", [{"topic": "dinner", "state": "Cap said dinner is noodles", "same": 0}])),
                             ok(out("Cap said it is rice now.", [{"topic": "dinner", "state": "Cap said dinner is rice now", "same": 0}]))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("noodles for dinner", 1))
    await mem.consolidate(chat)
    await store(db, owner("never mind, rice it is", 2))
    await mem.consolidate(chat)
    assert [m.text for m in await MemoryRepo(db).list_all() if m.kind == "thread"] == ["dinner: Cap said dinner is rice now."]


async def test_nagging_threads_are_dropped(db, clock):
    chat = owner("x").chat
    provider = FakeProvider([ok(out("Cap said there is a report to write.", [{"topic": "report", "state": "Finn urged Cap to hurry with the report", "same": 0}]))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("I have to write a report", 1))
    await mem.consolidate(chat)
    assert [m for m in await MemoryRepo(db).list_all() if m.kind == "thread"] == []


# ------------------------------------------------------------------ 3. recall: the latest state of a topic, no more digging up whole old summaries
async def add(db, kind, text, hours, keywords=""):
    return await MemoryRepo(db).add(kind=kind, text=text, importance=0.5, scope=owner("x").chat.key, subject_id="",
                                    subject_name="Cap", source_from_id=1, source_to_id=1,
                                    created_at=T0 + timedelta(hours=hours), keywords=keywords)


async def test_recall_uses_the_latest_state_of_a_topic(db, clock):
    await add(db, "episode", "Cap said someone claimed to be Finn's brother last night. Cap said there is a report to write, Finn went to dinner.", 0)
    for i in range(3):
        await add(db, "episode", f"Cap and Finn chatted about small matter number {i}.", 1 + i)
    mem = make_memory(db, clock, FakeProvider([]), episode_recent=3)
    clock.advance(hours=8)
    text = await mem.recall(owner("about writing the report", 2, at=clock.utcnow()), [])
    assert "Cap said there is a report to write, Finn went to dinner" in text  # no topic recorded yet: whole summaries are searched as before
    await add(db, "thread", "survey report: Cap said the survey report was finished long ago.", 5, "report training-report")
    text = await mem.recall(owner("about writing the report", 3, at=clock.utcnow()), [])
    assert "[What you have talked about with them (the latest state of each matter, go by this)]" in text
    assert "survey report: Cap said the survey report was finished long ago. (last came up" in text
    assert "Cap said there is a report to write, Finn went to dinner" not in text  # the old snapshot is not dug up again
    assert "chatted about small matter number 2" in text  # the latest few are included as before


async def test_topics_follow_the_current_message_and_skip_what_is_in_view(db, clock):
    from aichar.storage import MessageRepo
    await add(db, "thread", "survey report: Cap said the survey report was finished long ago.", 1, "report")
    tea = await add(db, "thread", "green tea at night: Cap asked whether Finn drinks green tea at night.", 2, "green tea")
    mem = make_memory(db, clock, FakeProvider([]))
    clock.advance(hours=8)
    hist = [m for m in await MessageRepo(db).recent(owner("x").chat, 10)]
    text = await mem.recall(owner("about the report", 2, at=clock.utcnow()), hist)
    assert "survey report: Cap said the survey report was finished long ago." in text and "green tea" not in text
    assert "What you have talked about" not in await mem.recall(owner("so tired today", 3, at=clock.utcnow()), [])  # words for time do not count
    # the last lines about the tea are still in the context window: not repeated
    await MemoryRepo(db).rewrite(tea, text="green tea at night: Cap asked whether Finn drinks green tea at night.", keywords="green tea",
                                 created_at=clock.utcnow(), source_to_id=50)
    assert "green tea" not in await mem._recall_threads(owner("green tea?", 4, at=clock.utcnow()), 40)
    assert "green tea" in await mem._recall_threads(owner("green tea?", 4, at=clock.utcnow()), 60)
