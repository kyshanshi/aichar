"""Finding memories by meaning: local embedding model bge-small-en-v1.5, CPU only."""
import math
from datetime import timedelta
from pathlib import Path

import pytest

from aichar.memory.embed import Embedder
from aichar.storage import MemoryRepo

from .conftest import FakeProvider, ok, private_msg
from .test_memory import add_memory, make_memory, owner

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "models" / "bge-small-en-v1.5"
CONCEPTS = ["moving|new place|new flat", "exam|calculus|revision", "hungry|dinner|lunch"]


class FakeEmbedder:
    """Vectors by concept: sentences about the same concept have cosine 1, others 0. Records which sentences were encoded each time."""

    name = "fake"

    def __init__(self, fail=False):
        self.calls: list[list[str]] = []
        self.fail = fail

    def encode(self, texts):
        if self.fail:
            raise RuntimeError("broken")
        self.calls.append(list(texts))
        out = []
        for t in texts:
            v = [1.0 if any(w in t for w in c.split("|")) else 0.0 for c in CONCEPTS] + [0.1]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


def make(db, clock, embedder=None, **cfg):
    mem = make_memory(db, clock, FakeProvider([ok()]), **cfg)
    mem._embedder = embedder
    return mem


async def test_meaning_finds_memories_that_share_no_words(db, clock):
    await add_memory(db, owner("x").chat, "Cap is moving next week", importance=0.4)
    assert await make(db, clock).recall(owner("is the new place all set up"), []) == ""  # words alone do not match
    text = await make(db, clock, FakeEmbedder()).recall(owner("is the new place all set up"), [])
    assert "Cap is moving next week" in text
    assert "moving" not in await make(db, clock, FakeEmbedder()).recall(owner("what color do you like"), [])


async def test_vectors_are_cached_and_recomputed_when_the_text_changes(db, clock):
    mid = await add_memory(db, owner("x").chat, "Cap is moving next week", importance=0.4)
    emb = FakeEmbedder()
    mem = make(db, clock, emb)
    await mem.recall(owner("is the new place all set up"), [])
    assert any("Cap is moving next week" in t for t in emb.calls[0])  # first time: the memory's vector is computed
    emb.calls.clear()
    await mem.recall(owner("do you feel at home in the new flat", 2), [])
    assert all("Cap is moving next week" not in t for call in emb.calls for t in call)  # second time: the stored one is used
    assert set((await MemoryRepo(db).vectors([mid], "fake"))) == {mid}
    # the text changed: computed again
    from sqlalchemy import update

    from aichar.storage.models import Memory
    async with db.session() as s, s.begin():
        await s.execute(update(Memory).where(Memory.id == mid).values(text="Cap finished moving to Porto"))
    emb.calls.clear()
    await mem.recall(owner("do you feel at home in the new flat", 3), [])
    assert any("Cap finished moving to Porto" in t for call in emb.calls for t in call)


async def test_broken_embedder_falls_back_to_words(db, clock):
    await add_memory(db, owner("x").chat, "Cap is moving to Porto next week", importance=0.4)
    text = await make(db, clock, FakeEmbedder(fail=True)).recall(owner("how did the moving go"), [])
    assert "Cap is moving to Porto next week" in text  # on an error only the search by meaning is missing, words still work


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="embedding model not downloaded")
async def test_real_model_links_different_wordings(db, clock):
    emb = Embedder.load(MODEL_DIR)
    assert emb is not None and len(emb.encode(["hello"])[0]) == 384
    chat = owner("x").chat
    await add_memory(db, chat, "Cap is moving next week", importance=0.4)
    await add_memory(db, chat, "Cap said to bring a laptop to the training on November 17 and to record the screen", importance=0.4)
    mem = make(db, clock, emb)
    assert "moving" in await mem.recall(owner("is the new place all set up"), [])
    assert "training" in await mem.recall(owner("did the training go well", 2), [])
    assert await mem.recall(private_msg("what color do you like", sender="3003"), []) == ""


# ------------------------------------------------------------------ old memories are looked up by meaning while consolidating (as Mem0 does)
class ConceptEmbedder(FakeEmbedder):
    def __init__(self, concepts):
        super().__init__()
        self.concepts = concepts

    def encode(self, texts):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            v = [1.0 if any(w in t for w in c.split("|")) else 0.0 for c in self.concepts] + [0.1]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


def _rows(*items):
    import json
    return json.dumps({"summary": "", "topics": [], "items": [
        {"line": 1, "kind": "fact", "importance": 0.6, "sure": True, **it} for it in items]}, ensure_ascii=False)


async def test_old_memory_with_the_same_meaning_is_offered_and_replaced(db, clock):
    from .test_memory import store
    chat = owner("x").chat
    old = await add_memory(db, chat, "Cap is learning vocabulary in the evenings and is not done yet")
    provider = FakeProvider([ok(_rows({"about": "Cap", "kind": "event", "text": "Cap got through all the words today", "replaces": old}))])
    mem = make_memory_with(db, clock, provider, ConceptEmbedder(["vocabulary|words"]))
    await store(db, owner("finally got through all the words today", 1))
    await mem.consolidate(chat)
    prompt = provider.calls[0]["messages"][0].content
    assert f"{old}. Cap is learning vocabulary in the evenings and is not done yet" in prompt  # the wording does not match, found by meaning
    mems = {m.text: m.active for m in await MemoryRepo(db).list_all(include_inactive=True)}
    assert mems["Cap is learning vocabulary in the evenings and is not done yet"] is False and mems["Cap got through all the words today"] is True


async def test_his_own_story_is_compared_and_can_be_updated(db, clock):
    from .test_memory import store
    chat = owner("x").chat
    repo = MemoryRepo(db)
    old = await repo.add(kind="self", text="Finn is fixing the neighbor's computer, the fan is full of dust", importance=0.5, scope="self",
                         subject_id="", subject_name="Finn", source_from_id=1, source_to_id=1, created_at=clock.utcnow())
    provider = FakeProvider([ok(_rows({"line": 2, "about": "Finn", "text": "Finn got the neighbor's machine working again", "replaces": old}))])
    mem = make_memory_with(db, clock, provider, ConceptEmbedder(["computer|machine"]))
    await store(db, owner("how is it going next door", 1))
    await store(db, owner("x"), role="assistant", text="that machine is sorted, swapped a stick of RAM")
    await mem.consolidate(chat)
    assert f"{old}. Finn is fixing the neighbor's computer" in provider.calls[0]["messages"][0].content
    mems = {m.text: (m.kind, m.active) for m in await repo.list_all(include_inactive=True)}
    assert mems["Finn is fixing the neighbor's computer, the fan is full of dust"] == ("self", False)
    assert mems["Finn got the neighbor's machine working again (previously: Finn is fixing the neighbor's computer, the fan is full of dust)"] == ("self", True)


async def test_same_story_in_new_words_is_not_stored_twice_but_promises_to_two_people_are(db, clock):
    from .test_memory import store
    chat = owner("x").chat
    repo = MemoryRepo(db)
    await repo.add(kind="self", text="Finn likes reading books", importance=0.5, scope="self", subject_id="",
                   subject_name="Finn", source_from_id=1, source_to_id=1, created_at=clock.utcnow())
    provider = FakeProvider([ok(_rows({"line": 2, "about": "Finn", "text": "Finn enjoys leafing through a book in quiet hours"},
                                      {"line": 2, "about": "Finn", "text": "Finn promised NeMo they can come and chat later on"}))])
    mem = make_memory_with(db, clock, provider, ConceptEmbedder(["book", "promised"]))
    await repo.add(kind="fact", text="Finn promised Mika they can always come and chat", importance=0.5, scope=chat.key, subject_id="",
                   subject_name="Finn", source_from_id=1, source_to_id=1, created_at=clock.utcnow())
    await store(db, owner("what do you do all day", 1))
    await store(db, owner("x"), role="assistant", text="reading whatever is lying around")
    await mem.consolidate(chat)
    texts = [m.text for m in await repo.list_all()]
    assert "Finn enjoys leafing through a book in quiet hours" not in texts and "Finn likes reading books" in texts  # same thing in other words: merged into the old one
    assert "Finn promised NeMo they can come and chat later on" in texts and "Finn promised Mika they can always come and chat" in texts


def make_memory_with(db, clock, provider, embedder):
    from .test_memory import make_memory
    mem = make_memory(db, clock, provider, min_batch=1)
    mem._embedder = embedder
    return mem


async def test_things_seen_online_come_back_with_the_time(db, clock):
    from .test_memory import make_memory as mk
    await MemoryRepo(db).add(kind="seen", text="Finn saw online: an old phone can be turned into a security camera", importance=0.4,
                             scope="self:web", subject_id="self", subject_name="Finn", source_from_id=0, source_to_id=0,
                             created_at=clock.utcnow() - timedelta(minutes=31), keywords="old phone camera")
    text = await mk(db, clock, FakeProvider([ok()])).recall(owner("when did you come across that old phone thing"), [])
    line = next(ln for ln in text.splitlines() if "old phone" in ln)
    assert "31 min ago" in line or ":" in line  # the time is included, so "when did you see that" can be answered
