"""Health and food limits have a path of their own; promised work does not go into long-term memory."""
from datetime import timedelta

import pytest

from aichar.core.events import ChatRef, InboundMessage, Segment
from aichar.memory import care
from aichar.memory.service import _owes, drop_draw_owed
from aichar.storage import MemoryRepo

from .test_memory import make_memory


@pytest.mark.parametrize("text,kind", [
    ("Robin is allergic to peanuts", "lasting"), ("Nora can't eat cilantro, the smell alone makes them sick", "lasting"), ("Coco has stomach problems and can't drink anything iced", "lasting"), ("Coco is afraid of dogs", "lasting"),
    ("Cap is afraid of heights", "lasting"), ("Nora sprained an ankle and it still hurts to walk", "passing"), ("NeMo caught a cold", "passing"),
    ("Coco used to be allergic to milk, but a check last year says they are no longer allergic", "over"), ("Robin can eat spicy food again now, the stomach is fine", "over"),
    ("Cap never stays up late", ""), ("Cap is most afraid of not getting an answer", ""), ("Kiwi had chicken soup with herbs for lunch", ""), ("I'm allergic to work", ""), ("Robin's roommate is allergic to seafood", ""),
    ("Cap never takes the short end of a deal", "")])
def test_kind(text, kind):
    assert care.kind_of(text) == kind


@pytest.mark.parametrize("text,part", [("my ankle is better now, thanks for asking", "ankle"), ("my cold is gone", "cold"), ("my phone is fine again", ""), ("his ankle is better now", ""), ("I'm much better", "")])
def test_recovering(text, part):
    assert care.recovering(text) == part


async def _add(repo, clock, text, sid, name, days=0, imp=0.5, kind="fact"):
    await repo.add(kind=kind, text=text, importance=imp, scope=f"console:private:{sid}", subject_id=sid, subject_name=name,
                   source_from_id=0, source_to_id=0, created_at=clock.utcnow() - timedelta(days=days))


def _msg(text, clock, sid="30001", name="Robin"):
    return InboundMessage(ChatRef("console", "private", sid), sid, name, (Segment.text(text),), True, "1", clock.utcnow())


async def test_allergy_is_always_there_and_never_fades(db, clock):
    repo = MemoryRepo(db)
    svc = make_memory(db, clock, None)
    await _add(repo, clock, "Robin is allergic to peanuts", "30001", "Robin", days=900)
    await _add(repo, clock, "Robin sprained an ankle", "30001", "Robin", days=30)
    await _add(repo, clock, "Nora can't eat cilantro", "30002", "Nora", days=2)
    out = await svc.recall(_msg("the library was packed today", clock), [])
    assert "allergic to peanuts" in out and "otherwise do not mention it" in out
    assert "sprained an ankle" not in out and "cilantro" not in out  # the passing one has expired; other people's are left out
    assert "can't eat cilantro" in await svc.recall(_msg("is there anything Nora can't eat", clock), [])


async def test_recovered_one_is_not_carried(db, clock):
    repo = MemoryRepo(db)
    svc = make_memory(db, clock, None)
    await _add(repo, clock, "Robin can't eat spicy food, it makes the stomach hurt", "30001", "Robin", days=60, imp=0.9)
    assert "can't eat spicy food" in await svc._care(_msg("you there?", clock))
    await _add(repo, clock, "Robin can eat spicy food again now, the stomach is fine", "30001", "Robin", days=1)
    assert "can't eat spicy food" not in await svc._care(_msg("you there?", clock))


async def test_unknown_injury_is_pointed_out(db, clock):
    repo = MemoryRepo(db)
    svc = make_memory(db, clock, None)
    await _add(repo, clock, "Nora sprained an ankle", "30002", "Nora", days=3, kind="event")
    assert "[Robin never told you]" in await svc.recall(_msg("my ankle is better now, thanks for asking", clock), [])
    assert "never told you]" not in await svc.recall(_msg("my ankle is better now", clock, "30002", "Nora"), [])


@pytest.mark.parametrize("text,owes", [
    ("Finn promised to draw an avatar for Robin", True), ("Finn promised to make slides for Cap", True), ("Finn said they will send the document to Nora when it is written", True),
    ("Finn promised to go hiking with Nora on Saturday", False), ("Finn promised to buy Robin an ice cream", False), ("Cap promised to draw a portrait of Finn", False),
    ("Robin promised the teacher to finish the watercolour tonight", False)])
def test_owed_work_is_not_a_memory(text, owes):
    assert _owes(text, "Finn") is owes


def test_summary_keeps_other_peoples_promises():
    others = {"Cap", "Robin"}
    assert drop_draw_owed("Cap asked Finn for slides, Finn promised to make the slides and send them to Cap. Cap went to class.", "Finn", others) == "Cap asked Finn for slides, Cap went to class."
    keep = "Robin said the watercolour is not finished yet and promised the teacher to paint the rest tonight."
    assert drop_draw_owed(keep, "Finn", others) == keep
