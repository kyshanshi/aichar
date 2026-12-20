"""Regression tests for how much company it can take: temporary engine and fake clock only, no real data, no real model."""
import asyncio
import sqlite3

import pytest

from aichar.emotion.service import person_id
from aichar.emotion.engine import (
    ENERGY_COST_CAP,
    SOCIAL_COST_CAP,
    Engine,
    Msg,
)

from .conftest import private_msg
from .test_emotion import make_emotion


def test_neutral_stranger_can_talk_without_fake_closeness(clock):
    eng = Engine(now=clock.utcnow().timestamp())
    rel = eng.rel("new")
    dec = eng.decide(Msg("new"), clock.utcnow().timestamp())
    assert rel.familiarity == rel.affinity == rel.closeness == 0
    assert rel.trust == 0.3
    assert dec.tier >= 2 and not dec.defer
    assert dec.parts["basic courtesy"] > 0
    assert eng.decide(Msg("new", directed=False), clock.utcnow().timestamp()).parts["basic courtesy"] == 0
    eng.db.close()


def test_rapid_turns_share_cost_cap_across_people(clock):
    now = clock.utcnow().timestamp()
    eng = Engine(now=now)
    for i in range(100):
        eng.note_interaction(f"p{i % 5}", now, effort=0.005)
    assert eng.core.social_need == pytest.approx(-SOCIAL_COST_CAP)
    assert eng.core.energy == pytest.approx(0.8 - ENERGY_COST_CAP)
    assert eng.core.mode == "normal"
    assert sum(r.interaction_count for r in eng.rels.values()) == 100
    eng.db.close()


def test_cost_budget_persists_and_expires(tmp_path, clock):
    path = str(tmp_path / "budget.db")
    now = clock.utcnow().timestamp()
    eng = Engine(path, now)
    for _ in range(100):
        eng.note_interaction("p", now, effort=0.005)
    eng.save()
    eng.db.close()
    eng = Engine(path, now)
    s0, e0 = eng.core.social_need, eng.core.energy
    eng.note_interaction("p", now)
    assert (eng.core.social_need, eng.core.energy) == (s0, e0)
    eng.advance(now + 601)
    s1 = eng.core.social_need
    eng.note_interaction("p", now + 601)
    assert eng.core.social_need < s1  # still charged after the window, not free forever
    eng.db.close()


@pytest.mark.parametrize("initial", [-0.65, -1.0])
def test_social_exhaustion_recovers_in_half_hour_of_rest(clock, initial):
    now = clock.utcnow().timestamp()
    eng = Engine(now=now)
    eng.core.social_need = initial
    eng.core.energy = 0.45
    eng.rel("p").last_interaction_at = now
    eng.advance(now)
    assert eng.core.mode == "solitude"
    eng.advance(now + 30 * 60)
    assert eng.core.social_need > -0.30
    assert eng.core.mode == "normal"
    eng.db.close()


def test_active_chat_is_not_counted_as_rest(clock):
    now = clock.utcnow().timestamp()
    eng = Engine(now=now)
    eng.core.social_need = -0.5
    eng.rel("p").last_interaction_at = now
    eng.advance(now + 60)
    assert eng.core.social_need == pytest.approx(-0.5 * 0.5 ** (60 / (3 * 3600)))
    eng.advance(now + 120)
    expected = -0.5 * 0.5 ** (90 / (3 * 3600)) * 0.5 ** (30 / 900)
    assert eng.core.social_need == pytest.approx(expected)
    eng.db.close()


def test_old_engine_database_upgrades_without_losing_relationship(tmp_path, clock):
    path = str(tmp_path / "old.db")
    now = clock.utcnow().timestamp()
    eng = Engine(path, now)
    eng.rel("old friend").affinity = 0.4
    eng.save()
    eng.db.close()
    # An old database from before the budget table existed; only temporary test data is touched.
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE interaction_budget")
    eng = Engine(path, now)
    assert eng.rel("old friend").affinity == 0.4
    eng.note_interaction("old friend", now)
    eng.save()
    assert eng.db.execute("SELECT recent FROM interaction_budget").fetchone()
    eng.db.close()


async def test_assessment_without_actual_reply_does_not_spend(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    s0, e0 = emo.eng.core.social_need, emo.eng.core.energy
    msg = private_msg("hello", sender="new")
    for _ in range(5):
        await emo.assess(msg)
    assert (emo.eng.core.social_need, emo.eng.core.energy) == (s0, e0)
    assert emo.eng.rel(person_id("fake", "new")).interaction_count == 0
    await emo.after_reply(msg, "oh hello")
    assert emo.eng.core.social_need < s0 and emo.eng.core.energy < e0
    assert emo.eng.rel(person_id("fake", "new")).interaction_count == 1
    emo.close()


async def test_exhausted_stranger_defers_without_rejection_script(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    emo.eng.core.social_need = -0.8
    emo.eng.core.energy = 0.4
    advice = await emo.assess(private_msg("hello", sender="new"))
    assert advice.reply and advice.defer_s == 120.0
    assert "just say one thing" not in advice.situation and "brush them off" not in advice.situation
    assert "not because of them" in advice.situation
    urgent = await emo.assess(private_msg("emergency, please help me", sender="new"))
    assert urgent.defer_s == 0
    emo.close()


async def test_concurrent_chats_only_charge_sent_rounds(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    msgs = [private_msg("hello", msg_id=str(i), sender=f"p{i}") for i in range(12)]
    await asyncio.gather(*(emo.assess(m) for m in msgs))
    assert sum(r.interaction_count for r in emo.eng.rels.values()) == 0
    await asyncio.gather(*(emo.after_reply(m, "hello") for m in msgs[:6]))
    assert sum(r.interaction_count for r in emo.eng.rels.values()) == 6
    assert emo.eng.core.mode == "normal"
    emo.close()


async def test_twenty_minutes_of_normal_stranger_chat_is_not_rejection(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    tiers = []
    for i in range(20):
        msg = private_msg("went for a walk today, the weather was lovely", msg_id=str(i), sender="new")
        advice = await emo.assess(msg)
        tiers.append(advice)
        await emo.after_reply(msg, "nice weather for a walk")
        clock.advance(seconds=60)
    assert all(a.reply and a.defer_s == 0 for a in tiers)
    assert emo.eng.core.mode == "normal"
    assert emo.eng.core.social_need > -0.25
    assert emo.eng.core.energy > 0.7
    emo.close()
