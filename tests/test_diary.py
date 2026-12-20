"""Writing the diary."""
from datetime import datetime, timedelta

from aichar.life.diary import DiaryWriter
from aichar.storage import MemoryRepo, StateRepo

from .conftest import TZ, private_msg
from .test_memory import OWNER, make_memory


class Brain:
    def __init__(self, text="Took a walk by the river today. Cap said the training is done, I'm really happy for them. Cooked something in the evening, beats having noodles every day."):
        self.text, self.prompts = text, []

    async def complete(self, task, messages):
        self.prompts.append(messages[-1].content)
        return type("R", (), {"text": self.text})()


class Feel:
    def __init__(self, feelings=(), energy=0.8):
        self.feelings, self.energy = list(feelings), energy

    def recent_feelings(self, since_ts, limit=20):
        return self.feelings

    async def snapshot(self):
        return {"energy": self.energy}


class Rng:
    def __init__(self, v):
        self.v = v

    def random(self):
        return self.v


def writer(db, tmp_path, brain, feel, rng):
    return DiaryWriter(router=brain, state=StateRepo(db), memories=MemoryRepo(db), emotion=feel,
                       folder=tmp_path / "diary", hour=21, base_chance=0.45, rng=Rng(rng))


async def test_writes_at_night_once_a_day_and_keeps_it(db, tmp_path):
    brain = Brain()
    await MemoryRepo(db).add(kind="episode", text="Cap said the training went fine and is done", importance=0.5, scope="console:private:1",
                             subject_id="1", subject_name="Cap", source_from_id=1, source_to_id=1,
                             created_at=datetime(2026, 11, 18, 12, 0, tzinfo=TZ))
    w = writer(db, tmp_path, brain, Feel(["happy: Cap's training is done"]), 0.1)
    assert not await w.daily(datetime(2026, 11, 18, 20, 0, tzinfo=TZ))  # not evening yet
    assert await w.daily(datetime(2026, 11, 18, 22, 0, tzinfo=TZ))
    assert "Cap said the training went fine and is done" in brain.prompts[0] and "happy: Cap's training is done" in brain.prompts[0]
    assert "by the river" in (tmp_path / "diary" / "2026-11-18.md").read_text(encoding="utf-8")
    assert not await w.daily(datetime(2026, 11, 18, 23, 0, tzinfo=TZ))  # only once a day
    again = writer(db, tmp_path, brain, Feel(), 0.0)  # "restart"
    assert not await again.daily(datetime(2026, 11, 18, 23, 30, tzinfo=TZ)) and len(brain.prompts) == 1
    # 1 am still belongs to this day
    assert not await again.daily(datetime(2026, 11, 19, 1, 0, tzinfo=TZ))


async def test_some_days_he_does_not_feel_like_writing(db, tmp_path):
    brain = Brain()
    w = writer(db, tmp_path, brain, Feel(energy=0.2), 0.5)  # tired: wants to write with 0.2, rolls 0.5, so it does not
    assert w.chance([], 0.2) < 0.45 < w.chance(["happy: x", "upset: y"], 0.8)
    assert not await w.daily(datetime(2026, 11, 18, 22, 0, tzinfo=TZ))
    assert brain.prompts == [] and not (tmp_path / "diary").exists()
    assert not await w.daily(datetime(2026, 11, 18, 23, 0, tzinfo=TZ))  # does not think about it twice on the same day


async def test_asking_about_the_diary_brings_it_up(db, clock, tmp_path):
    from .conftest import FakeProvider, ok
    mem = make_memory(db, clock, FakeProvider([ok()]))
    assert "You have not written anything lately" in await mem.recall(private_msg("do you keep a diary", sender=OWNER, at=clock.utcnow()), [])
    await MemoryRepo(db).put_single(kind="diary", scope="diary:2026-11-15", text="met Cap for the first time today, a bit nervous",
                                    subject_id="self", subject_name="Finn", created_at=clock.utcnow() - timedelta(hours=1))
    text = await mem.recall(private_msg("what did you write in your diary today", sender=OWNER, at=clock.utcnow()), [])
    assert "2026-11-15: met Cap for the first time today" in text and "you decide whether" in text
    assert "met Cap for the first time" not in await mem.recall(private_msg("are you nervous today", sender=OWNER, at=clock.utcnow()), [])
