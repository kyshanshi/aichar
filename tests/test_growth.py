"""How the personality grows: at most 3 proposals a day, waiting for approval; only approved ones reach the prompt, rejected ones never come back."""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from aichar.life.growth import Growth, parse
from aichar.storage import MemoryRepo

from .conftest import FakeProvider, ok

TZ = ZoneInfo("UTC")
NOW = datetime(2026, 11, 17, 11, 0, tzinfo=TZ)


def changes(*cs):
    return ok(json.dumps({"changes": list(cs)}, ensure_ascii=False))


class Feel:
    def recent_feelings(self, since_ts, limit=20):
        return ["happy: Cap won the cup"]


async def make(db, clock, tmp_path, replies):
    from aichar.core.config import RouteConfig
    from aichar.llm_router import LLMRouter
    from aichar.storage import LLMCallRepo
    from .conftest import llm_config
    await MemoryRepo(db).add(kind="self", text="Finn said sheet-pan dinners sound tasty, like a barbecue, and wants to look them up", importance=0.4, scope="self",
                             subject_id="self", subject_name="Finn", source_from_id=1, source_to_id=1,
                             created_at=NOW - timedelta(days=1))
    provider = FakeProvider(replies)
    cfg = llm_config()
    cfg.routes["life_plan"] = RouteConfig(models=["main"], retries=0)
    router = LLMRouter(config=cfg, providers={"p": provider}, calls=LLMCallRepo(db), clock=clock)
    return Growth(path=tmp_path / "growth.json", router=router, memories=MemoryRepo(db), emotion=Feel(),
                  core="slow to warm up; a bit stubborn"), provider


async def test_changes_wait_for_the_owner_before_taking_effect(db, clock, tmp_path):
    g, provider = await make(db, clock, tmp_path, [changes(
        {"kind": "interest", "text": "Finn has become a bit curious about sheet-pan dinners", "why": "talked about sheet-pan dinners on 11-16 and wanted to look them up", "same": 0},
        {"kind": "like", "text": "Finn likes hearing Cap talk about Catan", "why": "was happy when Cap won the cup", "same": 0})])
    assert await g.daily(NOW) == 2
    prompt = provider.calls[0]["messages"][0].content
    assert "sheet-pan dinners sound tasty, like a barbecue" in prompt and "happy: Cap won the cup" in prompt and "slow to warm up; a bit stubborn" in prompt
    assert g.note(NOW) == ""  # not approved yet: no effect
    g.decide([1], True, NOW)
    g.decide([2], False, NOW)
    note = g.note(NOW)
    assert note.startswith("[Tastes and opinions you have slowly formed lately]") and "Finn has become a bit curious about sheet-pan dinners" in note
    assert "Catan" not in note
    assert await g.daily(NOW + timedelta(hours=2)) == 0 and len(provider.calls) == 1  # only once a day


async def test_rejected_or_duplicate_changes_are_not_added_again(db, clock, tmp_path):
    g, provider = await make(db, clock, tmp_path, [
        changes({"kind": "like", "text": "Finn likes hearing Cap talk about Catan", "why": "x", "same": 0}),
        changes({"kind": "like", "text": "Finn likes hearing Cap talk about playing Catan", "why": "y", "same": 0},
                {"kind": "habit", "text": "Finn makes a cup of light tea in the evening", "why": "z", "same": 0})])
    await g.daily(NOW)
    g.decide([1], False, NOW)
    assert await g.daily(NOW + timedelta(days=1)) == 1  # nearly the same as the rejected one: not added again
    assert "rejected" in provider.calls[1]["messages"][0].content
    assert [it["text"] for it in g.load()["items"]] == ["Finn likes hearing Cap talk about Catan", "Finn makes a cup of light tea in the evening"]


async def test_approved_items_fade_from_the_prompt_when_not_seen_again(db, clock, tmp_path):
    g, _ = await make(db, clock, tmp_path, [changes({"kind": "habit", "text": "Finn makes a cup of light tea in the evening", "why": "z", "same": 0})])
    await g.daily(NOW)
    g.decide([1], True, NOW)
    assert "light tea" in g.note(NOW + timedelta(days=30))
    assert g.note(NOW + timedelta(days=60)) == ""  # not confirmed again for 45 days: left out of the prompt (still in the file)
    assert g.load()["items"][0]["status"] == "approved"


def test_parse_rejects_garbage():
    assert parse("nonsense") == []
    assert parse('{"changes": [{"kind": "x", "text": "a"}, {"kind": "like", "text": ""}]}') == []
    assert parse('{"changes": [{"kind": "like", "text": "Finn likes rainy days", "same": "2"}]}')[0]["same"] == 2


async def test_only_items_touching_the_topic_come_up(db, clock, tmp_path):
    g, _ = await make(db, clock, tmp_path, [changes(
        {"kind": "interest", "text": "Finn has taken a liking to old radios and other things that make a sound", "why": "x", "same": 0},
        {"kind": "habit", "text": "Finn has started to notice furniture upcycling and decides case by case if it is worth it", "why": "y", "same": 0})])
    await g.daily(NOW)
    g.decide([1, 2], True, NOW)
    assert g.note(NOW, topic="so bored today") == ""  # unrelated: left out (nobody goes on about their tastes all the time)
    assert g.note(NOW, topic="I'm at home") == ""
    radio = g.note(NOW, topic="did you fix that radio of yours")
    assert "old radios" in radio and "furniture upcycling" not in radio and "do not go on about them or bring them up yourself" in radio
    assert "furniture upcycling" in g.note(NOW, topic="could this old lamp be used for upcycling")
