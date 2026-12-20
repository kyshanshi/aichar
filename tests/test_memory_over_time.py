"""Five things that make memory more human:
corrected memories are replaced, dates are followed up on the day, an overall impression of each person, a summary per day (so past days can be asked about), and what is recalled often fades more slowly while the rest turns vague."""
import dataclasses
import json
from datetime import datetime, timedelta

from aichar.core.events import ChatRef
from aichar.storage import MemoryRepo, MessageRepo, StateRepo

from .conftest import TZ, FakeProvider, ok, private_msg
from .test_memory import T0, make_memory, owner, store


def rows(*items, summary=""):
    return json.dumps({"summary": summary, "topics": [], "items": [
        {"line": 1, "kind": "fact", "importance": 0.6, "sure": True, **it} for it in items]}, ensure_ascii=False)


async def fact(db, chat: ChatRef, text, *, kind="fact", importance=0.5, at=T0, subject="", recalls=0):
    repo = MemoryRepo(db)
    mid = await repo.add(kind=kind, text=text, importance=importance, scope=chat.key, subject_id=subject,
                         subject_name="", source_from_id=1, source_to_id=1, created_at=at)
    if recalls:
        await repo.mark_recalled([mid] * 1)
        for _ in range(recalls - 1):
            await repo.mark_recalled([mid])
    return mid


# ------------------------------------------------------------------ 1. corrected memories are replaced
async def test_correction_replaces_the_old_memory(db, clock):
    chat = owner("x").chat
    old = await fact(db, chat, "Cap has an eight o'clock class")
    provider = FakeProvider([ok(rows({"about": "Cap", "text": "Cap has a ten o'clock class", "replaces": old}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("actually my class is at ten, not at eight", 1))
    await mem.consolidate(chat)
    prompt = provider.calls[0]["messages"][0].content
    assert f"{old}. Cap has an eight o'clock class" in prompt and '"replaces"' in prompt
    mems = {m.text: m.active for m in await MemoryRepo(db).list_all(include_inactive=True)}
    # the old one is switched off (not deleted), the new one counts and keeps a note of what was said before
    assert mems == {"Cap has an eight o'clock class": False, "Cap has a ten o'clock class (previously: Cap has an eight o'clock class)": True}


async def test_his_own_words_cannot_overwrite_what_others_said(db, clock):
    chat = owner("x").chat
    old = await fact(db, chat, "Cap has a ten o'clock class")
    provider = FakeProvider([ok(rows({"line": 2, "about": "Cap", "text": "Cap has an eight o'clock class", "replaces": old}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("class again tomorrow", 1))
    await store(db, owner("x"), role="assistant", text="isn't yours at eight")
    await mem.consolidate(chat)
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Cap has a ten o'clock class"]


# ------------------------------------------------------------------ 2. following up on the day
async def test_things_with_a_date_come_up_on_the_day_until_he_asks(db, clock):
    chat = owner("x").chat
    provider = FakeProvider([ok(rows({"about": "Cap", "kind": "event", "text": "Cap has a training on November 16 and has to bring a laptop",
                                      "due": "2026-11-16", "keywords": ["training", "recording"]}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("I have a training tomorrow", 1))
    await mem.consolidate(chat)
    assert "[Dates coming up]" not in await mem.recall(owner("you there?", 2), [])  # the day has not come yet
    clock.advance(hours=20)  # 17:00
    text = await mem.recall(owner("you there?", 3, at=clock.utcnow()), [])
    assert "[Dates coming up]" in text and "Cap has a training on November 16" in text and "the day was today" in text
    # it asked already (something it said since the day came mentions the training): not brought up again
    await store(db, owner("x", 4, at=clock.utcnow()), role="assistant", text="how did the training go")
    history = await MessageRepo(db).recent(chat, 40)
    assert "[Dates coming up]" not in await mem.recall(owner("all done", 5, at=clock.utcnow()), history)
    assert "[Dates coming up]" not in await mem.recall(owner("you there?", 6, at=clock.utcnow()), [])


async def test_followup_is_dropped_after_a_few_reminders_and_only_for_that_person(db, clock):
    chat = owner("x").chat
    await MemoryRepo(db).add(kind="event", text="Cap has a job interview on Sunday", importance=0.6, scope=chat.key, subject_id="",
                             subject_name="Cap", source_from_id=1, source_to_id=1, created_at=T0, due_on="2026-11-16")
    mem = make_memory(db, clock, FakeProvider([ok()]))
    clock.advance(hours=15)
    assert "[Dates coming up]" not in await mem.recall(private_msg("you there?", sender="3003"), [])  # not mentioned to others
    shown = [("[Dates coming up]" in await mem.recall(owner("you there?", i, at=clock.utcnow()), [])) for i in range(6)]
    assert shown == [True, True, True, True, False, False]  # four reminders and it never asked: let it go
    clock.advance(days=3)
    assert "[Dates coming up]" not in await mem.recall(owner("you there?", 9, at=clock.utcnow()), [])


# ------------------------------------------------------------------ 3. overall impression of a person
async def test_impression_of_a_person_is_written_after_chatting_and_recalled_everywhere(db, clock):
    qing = dataclasses.replace(private_msg("my calculus exam is next week", sender="2002"), sender_name="Robin")
    provider = FakeProvider([ok(rows({"about": "Robin", "kind": "event", "text": "Robin has a calculus exam next week"},
                                     summary="Robin said the calculus exam is next week and sounded a bit nervous")),
                             ok("Robin is a student, busy with exams lately, likes to complain about homework and does not know Finn well yet.")])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, qing)
    await mem.consolidate(qing.chat)
    assert await mem.sweep() == 1  # nothing to consolidate this time: update the impression of Robin
    prompt = provider.calls[1]["messages"][0].content
    assert "overall impression of Robin" in prompt and "Robin has a calculus exam next week" in prompt and "Robin said the calculus exam is next week" in prompt
    text = await mem.recall(dataclasses.replace(private_msg("you there?", sender="2002", msg_id="2"), sender_name="Robin"), [])
    assert text.startswith("[Your impression of Robin] Robin is a student")
    group = dataclasses.replace(private_msg("you there?", sender="2002", msg_id="3"), chat=ChatRef("fake", "group", "9"))
    assert "[Your impression of Robin]" in await mem.recall(group, [])  # also there when Robin speaks in a group
    assert await mem.sweep() == 0 and len(provider.calls) == 2  # not updated again within 20 hours


# ------------------------------------------------------------------ 4. a summary per day
async def test_yesterday_is_summarized_and_past_days_can_be_asked(db, clock):
    await StateRepo(db).set("life.day:2026-11-15", {"blocks": [{"t": "14:00", "do": "take the books back to the library"}]}, clock.now())
    await MemoryRepo(db).add(kind="episode", text="Cap said there is a training tomorrow, Finn said to sleep early", importance=0.5,
                             scope=owner("x").chat.key, subject_id="", subject_name="Cap", source_from_id=1,
                             source_to_id=1, created_at=T0)
    provider = FakeProvider([ok("Finn took the books back to the library in the afternoon and talked with Cap about the next day's training in the evening.")])
    mem = make_memory(db, clock, provider)
    assert await mem.sweep() == 0  # the day is not over yet
    clock.advance(hours=13)  # 10:00
    assert await mem.sweep() == 1
    prompt = provider.calls[0]["messages"][0].content
    assert "November 15 (Sunday)" in prompt and "take the books back to the library" in prompt and "direct chat with Cap: Cap said there is a training tomorrow" in prompt
    assert await mem.sweep() == 0 and len(provider.calls) == 1  # written once per day only
    clock.advance(days=1)  # asked about "the day before yesterday"
    text = await mem.recall(owner("what did you do the day before yesterday", 2, at=clock.utcnow()), [])
    assert "[Those days]" in text and "(11-15, Sunday): Finn took the books back to the library in the afternoon" in text


def test_which_past_days_a_message_is_talking_about(db, clock):
    clock._now = datetime(2026, 11, 18, 12, 0, tzinfo=TZ).astimezone(clock._now.tzinfo)  # a Wednesday
    mem = make_memory(db, clock, FakeProvider([ok()]))
    assert mem._day_refs("what did you do the day before yesterday") == ["2026-11-16"]
    assert mem._day_refs("yesterday and three days ago") == ["2026-11-17", "2026-11-15"]
    assert mem._day_refs("what about Wednesday last week") == ["2026-11-11"]
    assert mem._day_refs("on the 12th") == ["2026-11-12"]
    assert mem._day_refs("how have you been these days") == ["2026-11-17", "2026-11-16", "2026-11-15"]
    assert mem._day_refs("what's for dinner today") == []


# ------------------------------------------------------------------ 5. what is recalled often stays, the rest turns vague
async def test_often_recalled_memories_fade_slower_and_old_ones_are_vague(db, clock):
    chat = owner("x").chat
    long_ago = T0 - timedelta(days=150)
    await fact(db, chat, "Cap once had a hamster called Coco and later on it ran away", kind="event", importance=0.3, at=long_ago)
    mem = make_memory(db, clock, FakeProvider([ok()]))
    text = await mem.recall(owner("do you remember Coco the hamster"), [])
    assert "[You vaguely remember" in text and "Cap once had a hamster called Coco" in text and "..." in text and "ran away" not in text
    repo = MemoryRepo(db)
    (a,) = await repo.list_all()
    for _ in range(10):  # recalled often: well remembered
        await repo.mark_recalled([a.id])
    (a,) = await repo.list_all()
    assert mem._freshness(a, clock.utcnow()) > 0.3
    text = await mem.recall(owner("do you remember Coco the hamster", 2), [])
    assert "[You remember]" in text and "ran away" in text


async def test_known_thing_gets_its_date_filled_in_when_mentioned_again(db, clock):
    chat = owner("x").chat
    old = await fact(db, chat, "Cap has a training tomorrow", kind="event")
    provider = FakeProvider([ok(rows({"about": "Cap", "kind": "event", "text": "Cap has a training on November 16",
                                      "same": old, "due": "2026-11-16"}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("the training tomorrow gets recorded too", 1))
    await mem.consolidate(chat)
    (m,) = await MemoryRepo(db).list_all()
    assert m.id == old and m.due_on == "2026-11-16"  # nothing new was added, the old one got its date


# ------------------------------------------------------------------ the report was done long ago and it kept asking
async def test_progress_is_kept_and_a_finished_task_replaces_the_todo(db, clock):
    chat = owner("x").chat
    todo = await fact(db, chat, "Cap has to write the survey report today", kind="event")
    provider = FakeProvider([ok(rows({"about": "Cap", "kind": "event", "text": "Cap finished the survey report",
                                      "replaces": todo}, summary="Cap said there was only one report and it was almost done, later said they were gaming (so it should be finished)"))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("almost done, it's just one report", 1))
    await store(db, owner("gaming now", 2))
    await mem.consolidate(chat)
    prompt = provider.calls[0]["messages"][0].content
    assert "not just \"almost done\"" in prompt and "so it should be finished" in prompt and f"{todo}. Cap has to write the survey report today" in prompt
    active = {m.text for m in await MemoryRepo(db).list_all()}
    assert "Cap has to write the survey report today" not in active and "Cap finished the survey report" in active


def test_reply_rule_says_check_before_asking_again():
    from aichar.character import PromptBuilder
    from .test_memory import PERSONA
    text = PromptBuilder(PERSONA).system_prompt()
    assert "do not ask again" in text and "Caring about something once is enough" in text
