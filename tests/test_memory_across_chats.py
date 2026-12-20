"""Things heard in one chat can be recalled in another; summaries that straddle the edge of the context window are not lost."""
import dataclasses
from datetime import timedelta
from pathlib import Path

from aichar.character import PromptBuilder, load_persona
from aichar.core.events import ChatRef
from aichar.storage import MemoryRepo, MessageRepo

from .conftest import FakeProvider, ok, private_msg
from .test_memory import PERSONA, T0, make_memory, owner, store

ROOT = Path(__file__).resolve().parents[1]


def qing(text, i=1, at=T0):
    return dataclasses.replace(private_msg(text, msg_id=f"q{i}", sender="2002", at=at), sender_name="Robin")


async def episode(db, chat: ChatRef, text, frm, to, *, subject="", at=T0, keywords=""):
    return await MemoryRepo(db).add(kind="episode", text=text, importance=0.5, scope=chat.key, subject_id="",
                                    subject_name=subject, source_from_id=frm, source_to_id=to, created_at=at,
                                    keywords=keywords)


# ------------------------------------------------------------------ across chats
async def test_what_was_said_in_one_chat_can_be_recalled_in_another(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await MemoryRepo(db).add(kind="event", text="Robin has a calculus exam next week", importance=0.6, scope=qing("x").chat.key,
                             subject_id="2002", subject_name="Robin", source_from_id=1, source_to_id=1, created_at=T0)
    # in a direct chat with someone else or in a group it comes up if the topic matches, in a section of its own that says it is about others
    other = await mem.recall(private_msg("is the calculus exam next week hard", sender="3003"), [])
    assert "[What you know about other people from elsewhere]" in other and "Robin has a calculus exam next week" in other
    assert "[You remember]" not in other
    group = dataclasses.replace(private_msg("is the calculus exam next week hard", sender="3003"), chat=ChatRef("fake", "group", "999"))
    assert "Robin has a calculus exam next week" in await mem.recall(group, [])
    assert "Robin" not in await mem.recall(private_msg("what should I have for dinner", sender="3003"), [])  # no match: does not come up
    assert "Robin" not in await mem.recall(private_msg("calculus is so hard", sender="3003"), [])  # only one word in common: left out
    assert "Robin has a calculus exam next week" in await mem.recall(private_msg("what's Robin up to lately", sender="3003"), [])  # the name is mentioned: included


async def test_episodes_from_elsewhere_come_up_when_the_topic_matches(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await episode(db, qing("x").chat, "Robin asked Finn to go hiking at the weekend, and Finn said they would think about it", 1, 2, subject="Robin",
                  at=T0 - timedelta(days=1), keywords="hiking weekend")
    text = await mem.recall(private_msg("going hiking at the weekend?", sender="3003"), [])
    assert "[From other chats]" in text and "yesterday 21:00, direct chat with Robin: Robin asked Finn to go hiking at the weekend" in text


async def test_anyone_who_asks_hears_who_came_but_only_when_asking(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, qing("want to go hiking together at the weekend", at=T0 - timedelta(minutes=20)))
    asked = await mem.recall(private_msg("did anyone write to you just now", sender="3003"), [])
    assert "[Who wrote to you lately]" in asked and "Robin" in asked and "want to go hiking together at the weekend" in asked
    assert "wrote to you lately" not in await mem.recall(private_msg("what should I have for dinner", sender="3003"), [])  # not asked: left out
    # to others, the owner's direct chat is shown with the owner's title, not the nickname
    await store(db, dataclasses.replace(owner("go to bed early tonight", 9, at=T0 - timedelta(minutes=5)), sender_name="NightFerry"))
    assert "- Cap (" in await mem.recall(private_msg("did anyone write to you just now", sender="3003", msg_id="z"), [])


def test_persona_and_prompt_no_longer_forbid_passing_things_on():
    text = PromptBuilder(PERSONA).system_prompt()
    assert "told you in private" not in text


# ------------------------------------------------------------------ the edge of the context window
async def test_digest_straddling_the_context_window_is_still_recalled(db, clock):
    """A summary covers lines 1 to 24 while the context window starts at line 10: lines 1 to 9 are in neither the context
    nor, if only fully scrolled-out summaries were recalled, in the summary."""
    mem = make_memory(db, clock, FakeProvider([ok()]))
    for i in range(1, 31):
        await store(db, owner(f"line number {i}", i, at=T0 + timedelta(minutes=i)))
    chat = owner("x").chat
    await episode(db, chat, "Cap said they are moving to Porto next week, and Finn promised to help", 1, 24)
    history = [h for h in await MessageRepo(db).recent(chat, 40) if h.id >= 10]
    text = await mem.recall(owner("you there?", 99, at=T0 + timedelta(hours=1)), history)
    assert "Cap said they are moving to Porto next week" in text
