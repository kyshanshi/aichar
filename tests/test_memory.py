"""Long-term memory tests: consolidation, recall, forgetting, privacy boundaries, and integration with the reply flow."""
import dataclasses
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aichar.character import PromptBuilder, load_persona
from aichar.character.prompt import gap_marker
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig, MemoryConfig, RouteConfig
from aichar.core.events import ChatRef
from aichar.event_bus import EventBus
from aichar.llm_router import LLMError, LLMRouter
from aichar.memory import MemoryService
from aichar.memory.text import grams, relevance, similarity
from aichar.storage import LLMCallRepo, MemoryRepo, MessageRepo, StateRepo

from .conftest import TZ, FakeProvider, group_msg, llm_config, ok, private_msg

ROOT = Path(__file__).resolve().parents[1]
PERSONA = load_persona(ROOT / "config" / "persona.example.yaml").model_copy(update={"name": "Finn", "owner_title": "Cap"})
OWNER = "1001"
T0 = datetime(2026, 11, 15, 21, 0, tzinfo=TZ)


def facts(*items) -> str:
    return json.dumps([{"about": a, "kind": k, "text": t, "importance": i} for a, k, t, i in items], ensure_ascii=False)


def router_with(db, clock, provider) -> LLMRouter:
    cfg = llm_config()
    cfg.routes["memory_consolidate"] = RouteConfig(models=["main"], retries=0)
    return LLMRouter(config=cfg, providers={"p": provider}, calls=LLMCallRepo(db), clock=clock)


def make_memory(db, clock, provider, **cfg) -> MemoryService:
    return MemoryService(
        messages=MessageRepo(db), memories=MemoryRepo(db), state=StateRepo(db), router=router_with(db, clock, provider),
        clock=clock, config=MemoryConfig(enabled=True, **cfg), persona_name="Finn",
        owner_ids={"fake": OWNER}, owner_title="Cap",
    )


async def store(db, msg, role="user", text=None):
    await MessageRepo(db).add(
        msg.chat, role=role, sender_id=msg.sender_id if role == "user" else "self",
        sender_name=msg.sender_name if role == "user" else "Finn", text=text or msg.text, segments=msg.segments,
        platform_msg_id=msg.platform_msg_id if role == "user" else "", created_at=msg.sent_at,
    )


def owner(text, i=1, at=T0):
    return private_msg(text, msg_id=str(i), sender=OWNER, at=at)


# ---------------------------------------------------------------- text matching

def test_grams_drop_function_words_and_match_content_words():
    assert "mov" in grams("I am moving to Porto next week") and "porto" in grams("I am moving to Porto next week")
    assert not any("your" in g or "too" in g for g in grams("your notes are too messy"))
    q = grams("how is the moving going")
    assert relevance(q, grams("Cap is moving to Porto next week")) > 0
    assert relevance(q, grams("Robin has a cat")) == 0
    assert similarity(grams("Cap will be moving to Porto next week"), grams("Cap is moving to Porto next week")) > 0.6


def test_gap_marker():
    assert gap_marker(None, T0) == "" and gap_marker(T0, T0 + timedelta(minutes=50)) == ""
    assert gap_marker(T0, T0 + timedelta(hours=3, minutes=10)) == "(3 hours later)"
    assert gap_marker(T0, T0 + timedelta(days=2, hours=5)) == "(2 days later)"


def test_late_marker_says_when_it_was_sent():
    # A message from the night before seen the next morning must not be treated as just sent
    from datetime import timezone
    from zoneinfo import ZoneInfo
    from aichar.character.prompt import late_marker, when_said
    utc = ZoneInfo("UTC")
    now = datetime(2026, 11, 26, 7, 39, tzinfo=utc)
    m = late_marker(datetime(2026, 11, 25, 22, 51, tzinfo=timezone.utc), now)
    assert "last night at 22:51" in m and "07:39" in m and "over 8 h later" in m
    assert late_marker(now - timedelta(minutes=10), now) == "" and late_marker(None, now) == ""
    assert when_said(datetime(2026, 11, 26, 1, 5, tzinfo=utc), now) == "in the night at 01:05"
    assert when_said(datetime(2026, 11, 25, 15, 0, tzinfo=utc), now) == "yesterday afternoon at 15:00"


# ---------------------------------------------------------------- consolidation

async def test_consolidation_waits_for_a_full_batch(db, clock):
    provider = FakeProvider([ok(facts(("Cap", "fact", "Cap is moving to Porto next week", 0.8)))])
    mem = make_memory(db, clock, provider, consolidate_every=4, min_batch=3)
    chat = owner("x").chat
    for i in range(3):
        await store(db, owner(f"line {i}", i))
        await mem.after_message(chat)
    assert provider.calls == []  # Not enough messages yet, do not spend a call
    await store(db, owner("I am moving to Porto next week", 9))
    await mem.after_message(chat)
    assert len(provider.calls) == 1
    transcript = provider.calls[0]["messages"][0].content
    assert "Cap: I am moving to Porto next week" in transcript and "[11-15 21:00]" in transcript  # Owner uses call name, with timestamp
    items = await MemoryRepo(db).list_all()
    assert [(m.kind, m.text, m.subject_id, m.scope) for m in items] == [
        ("fact", "Cap is moving to Porto next week", OWNER, chat.key)
    ]
    await mem.after_message(chat)
    assert len(provider.calls) == 1  # Consolidated messages are not consolidated a second time


async def test_idle_batch_is_consolidated_even_if_small(db, clock):
    provider = FakeProvider([ok("[]")])
    mem = make_memory(db, clock, provider, consolidate_every=24, min_batch=3, idle_hours=3)
    chat = owner("x").chat
    for i in range(3):
        await store(db, owner(f"line {i}", i))
    await mem.after_message(chat)
    assert provider.calls == []
    clock.advance(hours=4)  # These lines have been sitting for 4 hours
    await mem.after_message(chat)
    assert len(provider.calls) == 1 and await MemoryRepo(db).list_all() == []  # Model says nothing worth remembering


async def test_same_thing_mentioned_again_refreshes_instead_of_duplicating(db, clock):
    provider = FakeProvider([
        ok(facts(("Cap", "fact", "Cap is moving to Porto next week", 0.5))),
        ok(facts(("Cap", "fact", "Cap will be moving to Porto next week", 0.9))),
    ])
    mem = make_memory(db, clock, provider, consolidate_every=1)
    chat = owner("x").chat
    await store(db, owner("I am moving next week", 1))
    await mem.after_message(chat)
    later = T0 + timedelta(days=2)
    await store(db, owner("moving to Porto next week", 2, at=later))
    await mem.after_message(chat)
    items = await MemoryRepo(db).list_all()
    assert len(items) == 1 and items[0].importance == 0.9 and items[0].created_at == later


async def test_failed_call_retries_later_but_garbage_output_is_skipped(db, clock):
    provider = FakeProvider([LLMError("503", retryable=True), ok("I cannot"), ok(facts(("Cap", "event", "Cap treated Finn to pizza", 0.4)))])
    mem = make_memory(db, clock, provider, consolidate_every=1)
    chat = owner("x").chat
    await store(db, owner("let's go get pizza", 1))
    await mem.after_message(chat)  # Call failed: cursor does not advance
    await mem.after_message(chat)  # Retry: unparseable output skips this batch to avoid wasting calls
    assert len(provider.calls) == 2 and await MemoryRepo(db).list_all() == []
    await mem.after_message(chat)
    assert len(provider.calls) == 2  # This batch has already been skipped
    await store(db, owner("that pizza was great", 2))
    await mem.after_message(chat)
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Cap treated Finn to pizza"]


async def test_malformed_items_are_dropped_individually(db, clock):
    raw = json.dumps([{"text": ""}, {"about": "Cap", "kind": "weird", "text": "Cap likes spicy food", "importance": 9}, "x"], ensure_ascii=False)
    mem = make_memory(db, clock, FakeProvider([ok(raw)]), consolidate_every=1)
    await store(db, owner("I love spicy food", 1))
    await mem.after_message(owner("x").chat)
    (m,) = await MemoryRepo(db).list_all()
    assert (m.kind, m.importance) == ("event", 1.0)  # Unknown kind is treated as event, importance clamped to 0-1


# ---------------------------------------------------------------- recall

async def add_memory(db, chat: ChatRef, text, *, subject=OWNER, kind="event", importance=0.5, at=T0):
    return await MemoryRepo(db).add(kind=kind, text=text, importance=importance, scope=chat.key, subject_id=subject,
                                    subject_name="", source_from_id=1, source_to_id=1, created_at=at)


async def test_recall_picks_relevant_memories_without_calling_the_model(db, clock):
    provider = FakeProvider([ok("should not be called")])
    mem = make_memory(db, clock, provider)
    chat = owner("x").chat
    await add_memory(db, chat, "Cap is moving to Porto next week")
    await add_memory(db, chat, "Cap's cat is named Biscuit")
    text = await mem.recall(owner("how is packing for moving going"), [])
    assert text.startswith("[You remember]") and "moving to Porto" in text and "Biscuit" not in text
    assert "- today " in text  # Includes date written as today/yesterday rather than a raw date so the model does not miscalculate
    assert provider.calls == []
    assert (await MemoryRepo(db).list_all())[0].recall_count == 1


async def test_important_facts_about_the_speaker_come_up_even_off_topic(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    chat = owner("x").chat
    await add_memory(db, chat, "Cap's birthday is March 9", kind="fact", importance=0.9)
    await add_memory(db, chat, "Cap had barbecue last week", importance=0.3)
    text = await mem.recall(owner("you there?"), [])
    assert "birthday" in text and "barbecue" not in text


async def test_ordinary_events_fade_but_important_facts_do_not(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]), half_life_days=14)
    chat = owner("x").chat
    old = T0 - timedelta(days=365)
    await add_memory(db, chat, "Cap visited Porto last year", importance=0.2, at=old)
    await add_memory(db, chat, "Cap loves the Porto riverfront", kind="fact", importance=0.9, at=old)
    await add_memory(db, chat, "Cap said yesterday he wants to go back to Porto", importance=0.4, at=T0 - timedelta(days=1))
    lines = (await mem.recall(owner("how is Porto"), [])).splitlines()[1:]
    assert "loves the Porto riverfront" in lines[0]  # Important fact from a year ago still ranks first
    assert "said yesterday he wants to go back to Porto" in lines[1]
    assert len(lines) == 2  # Minor event from a year ago is no longer recalled
    assert len(await MemoryRepo(db).list_all()) == 3  # Data is still kept, not deleted


async def test_private_memories_never_leak_into_other_chats(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]), share_across_chats=False)  # Old rule (privacy boundary)
    secret_chat = private_msg("x", sender="2002").chat
    await add_memory(db, secret_chat, "Robin quietly told Finn he is quitting his job to move to Porto", subject="2002", importance=0.9, kind="fact")
    group = ChatRef("fake", "group", "9001")
    await add_memory(db, group, "Robin said in the group that he got a cat named Porto", subject="2002")

    # Owner asks in direct chat: only recalls what was said publicly in the group, not what Robin said privately
    to_owner = await mem.recall(owner("what is going on with Robin and Porto"), [])
    assert "got a cat" in to_owner and "quitting" not in to_owner
    # In the group: also does not recall direct chat content
    in_group = await mem.recall(dataclasses.replace(group_msg("Robin Porto", mentioned=True), sender_id="3003"), [])
    assert "got a cat" in in_group and "quitting" not in in_group
    # Third person in direct chat: only recalls things from other groups about themselves, so nothing here
    assert await mem.recall(private_msg("is Robin going to Porto", sender="3003"), []) == ""
    # Direct chat with Robin himself: recalls both
    with_him = await mem.recall(private_msg("about me going to Porto", sender="2002"), [])
    assert "quitting" in with_him and "got a cat" in with_him


async def test_deactivated_memory_is_not_recalled_but_not_deleted(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    chat = owner("x").chat
    mid = await add_memory(db, chat, "Cap is moving to Porto next week")
    assert await MemoryRepo(db).set_active(mid, False)
    assert await mem.recall(owner("finished moving yet"), []) == ""
    assert len(await MemoryRepo(db).list_all(include_inactive=True)) == 1


async def test_recall_respects_budget(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]), recall_max_items=2, recall_max_chars=200)
    chat = owner("x").chat
    for i in range(5):
        await add_memory(db, chat, f"Cap mentioned plans for moving to Porto for the {i}th time")
    assert len((await mem.recall(owner("moving to Porto"), [])).splitlines()) == 1 + 2


# ---------------------------------------------------------------- reply flow integration

def make_conversation(db, clock, transport, provider, memory, **cfg):
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, **cfg)
    ConversationService(
        bus=bus, transport=transport, router=router_with(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
        rng=random.Random(0), memory=memory,
    )
    return bus


async def test_he_remembers_after_the_conversation_has_scrolled_away(db, clock, transport):
    """Core scenario: still remembers something mentioned days ago after lots of other chat."""
    chat_provider = FakeProvider([ok("yeah")])
    memo_provider = FakeProvider([ok(facts(("Cap", "fact", "Cap is moving to Porto next week", 0.8)))])
    mem = make_memory(db, clock, memo_provider, consolidate_every=6)
    bus = make_conversation(db, clock, transport, chat_provider, mem, history_turns=4)

    await bus.publish(owner("I am moving to Porto next week", 1))
    for i in range(2, 12):  # Lots of other chat since then, so the moving line is long past the last 4 messages
        await bus.publish(owner(f"small talk line {i}", i, at=T0 + timedelta(minutes=i)))
    clock.advance(days=3)
    await bus.publish(owner("do you still remember the moving", 99, at=T0 + timedelta(days=3)))

    last_call = chat_provider.calls[-1]["messages"]
    history_text = " ".join(m.content for m in last_call[1:-1])
    assert "I am moving to Porto next week" not in history_text  # Original line is no longer in context
    final = last_call[-1].content
    assert "[You remember]" in final and "Cap is moving to Porto next week" in final  # Still present in memory
    assert "(2 days later)" in final or "(3 days later)" in final  # Also knows a few days have passed
    assert last_call[0].content == chat_provider.calls[0]["messages"][0].content  # System prompt unchanged


async def test_watched_group_chatter_becomes_memory(db, clock, transport):
    memo_provider = FakeProvider([ok(facts(("Walt", "event", "Walt said he is going hiking this weekend", 0.5)))])
    chat_provider = FakeProvider([ok("count me in")])
    mem = make_memory(db, clock, memo_provider, consolidate_every=3)
    bus = make_conversation(db, clock, transport, chat_provider, mem, groups={"9001": {"watch": True}})
    await bus.publish(group_msg("going hiking this weekend", mentioned=False, msg_id="1"))
    await bus.publish(group_msg("anyone want to come", mentioned=False, msg_id="2"))
    await bus.publish(group_msg("nice weather", mentioned=False, msg_id="3"))
    assert transport.sent == [] and chat_provider.calls == []  # Not addressed: said nothing, reply model never called
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Walt said he is going hiking this weekend"]  # Still remembered it

    await bus.publish(group_msg("are you going hiking", mentioned=True, msg_id="4"))
    assert "Walt said he is going hiking this weekend" in chat_provider.calls[0]["messages"][-1].content


async def test_unwatched_group_is_not_stored_or_remembered(db, clock, transport):
    memo_provider = FakeProvider([ok(facts(("Walt", "event", "should not appear", 0.5)))])
    mem = make_memory(db, clock, memo_provider, consolidate_every=1)
    bus = make_conversation(db, clock, transport, FakeProvider([ok()]), mem)
    await bus.publish(group_msg("going hiking this weekend", mentioned=True, msg_id="1"))
    assert memo_provider.calls == [] and await MemoryRepo(db).list_all() == []


async def test_broken_memory_never_blocks_a_reply(db, clock, transport):
    class Broken:
        async def recall(self, msg, history):
            raise RuntimeError("broken")

        async def after_message(self, chat):
            raise RuntimeError("broken again")

    provider = FakeProvider([ok("here")])
    bus = make_conversation(db, clock, transport, provider, Broken())
    await bus.publish(owner("you there?"))
    assert [m.text for m in transport.sent] == ["here"]
