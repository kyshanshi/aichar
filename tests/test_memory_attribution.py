"""Do not attribute things about others from elsewhere to the current speaker; ignore lewd group jokes and transient self states; verify claims others make about the character's background."""
import dataclasses
import json

from aichar.core.events import ChatRef
from aichar.storage import MemoryRepo

from .conftest import FakeProvider, ok, private_msg
from .test_memory import T0, make_memory, owner, store


def rows(*items):
    return json.dumps({"summary": "", "items": [{"line": 1, "kind": "fact", "importance": 0.5, "sure": True, **it}
                                                for it in items]}, ensure_ascii=False)


async def test_someone_elses_matters_are_kept_apart(db, clock):
    await MemoryRepo(db).add(kind="fact", text="Cap said the report was already finished", importance=0.5, scope=owner("x").chat.key,
                             subject_id="", subject_name="Cap", source_from_id=1, source_to_id=1, created_at=T0)
    mem = make_memory(db, clock, FakeProvider([]))
    nemo = private_msg("this training report is so hard to write", sender="3003")
    assert "report was already finished" not in await mem.recall(nemo, [])  # Only shares one word ('report'): not included
    ask = private_msg("is the report finished yet", sender="3003")
    text = await mem.recall(ask, [])  # Matches two words: included, but in a separate section marked as about someone else
    assert f"[What you know about other people from elsewhere] (this is about others, not {ask.sender_name}" in text
    assert "- today Cap said the report was already finished" in text.split("[What you know about other people from elsewhere")[1]
    assert "[You remember]" not in text


async def test_group_lewd_jokes_and_his_passing_states_are_not_kept(db, clock):
    group_msg = dataclasses.replace(private_msg("haha", sender="2002"), chat=ChatRef("fake", "group", "9"))
    provider = FakeProvider([ok(rows({"about": "Robin", "text": "Robin said BDSM bondage play is so fun and wants to try it sometime"},
                                     {"about": "Robin", "text": "Robin said they are learning to draw"}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, group_msg)
    await mem.consolidate(group_msg.chat)
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Robin said they are learning to draw"]


async def test_his_passing_state_is_not_a_lasting_self_fact(db, clock):
    provider = FakeProvider([ok(rows({"about": "Finn", "text": "Finn just got back from the river with all the groceries"},
                                     {"about": "Finn", "text": "Finn usually only drinks light tea"}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("do you drink tea at night", 1))
    await mem.consolidate(owner("x").chat)
    assert [m.text for m in await MemoryRepo(db).list_all()] == ["Finn usually only drinks light tea"]


async def test_others_talking_about_his_origin_must_be_verified(db, clock):
    chat = private_msg("x", sender="3003").chat
    provider = FakeProvider([ok(rows({"about": "Mika", "kind": "event", "text": "Mika said they will keep improving Finn's memory system"}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, private_msg("I'll keep working on your memory system tomorrow", sender="3003"))
    await mem.consolidate(chat)
    assert [(m.kind, m.text) for m in await MemoryRepo(db).list_all()] == [("claim", "Mika said they will keep improving Finn's memory system")]


def test_lewd_clauses_are_dropped_from_group_summaries():
    from aichar.memory.service import _drop_lewd
    assert _drop_lewd("Alex complained about bad teammates; Sam said GG just means turtling. Pat brought up BDSM bondage play and said they want to try it.") == "Alex complained about bad teammates; Sam said GG just means turtling."
    assert _drop_lewd("Pat sent a few erotic NSFW pictures and asked which pose looked best.") == ""


async def test_verification_questions_wait_for_the_right_moment(db, clock):
    from datetime import timedelta
    from aichar.storage.repos import StoredMessage
    await MemoryRepo(db).add(kind="claim", text="Mika said they will keep improving Finn's memory system", importance=0.6,
                             scope=private_msg("x", sender="3003").chat.key, subject_id="3003", subject_name="Mika",
                             source_from_id=1, source_to_id=1, created_at=T0 - timedelta(hours=2))
    mem = make_memory(db, clock, FakeProvider([]))
    now = clock.utcnow()
    chatting = [StoredMessage("user", "x", "Cap", "I ordered roast chicken rice", now - timedelta(minutes=2), 1),
                StoredMessage("assistant", "self", "Finn", "roast chicken rice is good", now - timedelta(minutes=1), 2)]
    # Currently talking about food: does not butt in
    assert "Things you want to check with" not in await mem.recall(owner("my delivery isn't here yet", 3, at=now), chatting)
    # Happens to touch on the related topic: includes it
    assert "Mika said they will keep improving Finn's memory system" in await mem.recall(owner("your memory system seems a bit off", 4, at=now), chatting)
    # Within 3 hours after showing it, does not bring it up again even when the chat goes idle
    assert "Things you want to check with" not in await mem.recall(owner("mm", 5, at=now), chatting)
    clock.advance(hours=4)
    later = clock.utcnow()
    calm = [StoredMessage("user", "x", "Cap", "finished eating", later - timedelta(minutes=2), 6)]
    assert "Things you want to check with" not in await mem.recall(owner("the delivery was really good", 7, at=later), calm)  # Still talking about something else
    text = await mem.recall(owner("haha", 8, at=later), calm)  # Closing remark: chat has come to a pause, can casually ask one item
    assert "Mika said they will keep improving Finn's memory system" in text and "The chat has come to a pause" in text


async def test_one_person_many_names(db, clock):
    from aichar.storage import MessageRepo
    repo = MessageRepo(db)
    g = ChatRef("fake", "group", "9")
    p = private_msg("x", sender="2002").chat
    for chat, name in ((p, "Dot"), (p, "Dot"), (g, "Nico")):
        await repo.add(chat, role="user", sender_id="2002", sender_name=name, text="hi", segments=(), platform_msg_id="",
                       created_at=T0)
    mem = make_memory(db, clock, FakeProvider([]))
    # Someone in the group mentions 'Nico': notes that Nico is Dot
    group_msg = dataclasses.replace(private_msg("what did Nico just say", sender="3003"), chat=g)
    assert "- Dot, Nico are the same person" in await mem.recall(group_msg, [])
    # Also included in a direct chat with this person
    assert "Dot, Nico" in await mem.recall(dataclasses.replace(private_msg("u there", sender="2002"), sender_name="Dot"), [])
    # Unrelated person, not mentioned: omitted
    assert "same person" not in await mem.recall(private_msg("u there", sender="3003"), [])


async def test_consolidation_knows_the_relation_and_his_earlier_words(db, clock):
    from datetime import timedelta
    provider = FakeProvider([ok(json.dumps({"summary": "", "items": []}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    mem._relation = "The relationship with Cap is like mentor and student; Cap is the mentor."
    await store(db, owner("x"), role="assistant", text="just put dinner on the table, eating now")
    group_msg = dataclasses.replace(private_msg("@Finn this is my student", sender="2002", at=T0 + timedelta(minutes=30)),
                                    chat=ChatRef("fake", "group", "9"))
    await store(db, group_msg)
    await mem.consolidate(group_msg.chat)
    prompt = provider.calls[0]["messages"][0].content
    assert "Background: The relationship with Cap is like mentor and student; Cap is the mentor." in prompt and '"@Finn this is my student" says that Finn is their student' in prompt
    assert "what was actually said" in prompt and "just put dinner on the table, eating now" in prompt


# ------------------------------------------------------------------ Tone tags and exact words back then
async def test_jokes_are_not_kept_and_unsure_ones_are_marked(db, clock):
    from aichar.memory.service import UNSURE_MARK
    provider = FakeProvider([ok(rows({"about": "Cap", "text": "Cap is going to Mars tomorrow", "tone": "joke"},
                                     {"about": "Cap", "text": "Cap said they are going to sell Finn", "tone": "unsure"},
                                     {"about": "Cap", "text": "Cap has a pottery class on Friday"}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("I'm going to Mars tomorrow, got training Friday", 1))
    await mem.consolidate(owner("x").chat)
    assert '"joke"' in provider.calls[0]["messages"][0].content
    texts = sorted(m.text for m in await MemoryRepo(db).list_all())
    assert texts == sorted(["Cap has a pottery class on Friday", "Cap said they are going to sell Finn" + UNSURE_MARK])


async def test_recall_brings_the_original_words(db, clock):
    await store(db, owner("I have a pottery class on Friday, so annoying", 1))
    repo = MemoryRepo(db)
    first = (await __import__("aichar.storage", fromlist=["MessageRepo"]).MessageRepo(db).recent(owner("x").chat, 1))[0]
    await repo.add(kind="fact", text="Cap has a pottery class on Friday", importance=0.7, scope=owner("x").chat.key, subject_id="",
                   subject_name="Cap", source_from_id=first.id, source_to_id=first.id, created_at=T0)
    mem = make_memory(db, clock, FakeProvider([]))
    text = await mem.recall(owner("what time is the Friday pottery class again", 2), [])
    assert "[Exact words back then]" in text and "I have a pottery class on Friday, so annoying" in text


async def test_original_words_stay_in_their_own_chat(db, clock):
    from aichar.storage import MessageRepo
    other = private_msg("can I chat with you often", sender="3003", msg_id="o1")
    await store(db, other)  # A line from another chat whose ID falls in between: must not be attached to this memory
    await store(db, owner("got a pottery class Friday, so annoying", 2))
    rows = await MessageRepo(db).recent(owner("x").chat, 1)
    await MemoryRepo(db).add(kind="fact", text="Cap has a pottery class on Friday", importance=0.7, scope=owner("x").chat.key,
                             subject_id="", subject_name="Cap", source_from_id=1, source_to_id=rows[0].id,
                             created_at=T0)
    text = await make_memory(db, clock, FakeProvider([])).recall(owner("what time is the Friday pottery class", 3), [])
    words = text.split("[Exact words back then]")[1].split("\n[")[0]
    assert "got a pottery class Friday, so annoying" in words and "chat with you often" not in words


def test_repeated_acks_count_as_acks():
    from aichar.conversation.common import _is_ack
    assert _is_ack("fine fine") and _is_ack("alright alright") and _is_ack("mm okay")
    assert not _is_ack("fine fine, good night") and not _is_ack("I'm so tired")
