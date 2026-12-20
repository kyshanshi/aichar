"""Tests for fatigue and recovery, chat summaries, the owner knowing who wrote to the character, sleep/wake/backfill, morning/goodnight greetings, and proactive outreach.
All use a fake clock, fake model, and temporary database; no production data is touched and no messages are sent."""
import dataclasses
import json
import random
from datetime import datetime, timedelta

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig, LifeConfig
from aichar.core.events import ChatRef
from aichar.emotion.engine import REST_CEIL, Engine
from aichar.event_bus import EventBus
from aichar.life import LifeService
from aichar.storage import MemoryRepo, MessageRepo, StateRepo

from .conftest import TZ, FakeProvider, ok, private_msg
from .test_emotion import OWNER, make_emotion, make_router
from .test_memory import PERSONA, T0, make_memory, owner, store

OWNER_CHAT = ChatRef("fake", "private", OWNER)
HOUR = 3600.0


def at(clock, y, mo, d, h, mi=0):
    clock._now = datetime(y, mo, d, h, mi, tzinfo=TZ).astimezone(clock._now.tzinfo)


# ------------------------------------------------------------------ Fatigue and recovery
def test_energy_drops_slowly_and_rest_brings_it_back(clock):
    now = clock.utcnow().timestamp()  # 21:00, still well before the default sleep window
    eng = Engine(now=now)
    for i in range(180):  # Chat continuously for three hours, one turn per minute
        eng.note_interaction("p", now + i * 60, effort=0.0018)
    assert eng.core.energy > 0.45  # Previously the same intensity would drop below 0.2
    eng2 = Engine(now=now)
    eng2.core.energy = 0.25
    eng2.advance(now + 3 * HOUR)  # No one writes, rests for three hours
    assert 0.35 < eng2.core.energy <= REST_CEIL
    eng2.advance(now + 3.5 * HOUR)
    assert eng2.core.energy <= REST_CEIL  # Resting alone cannot restore it to full; sleep is needed
    eng.db.close(), eng2.db.close()


def test_sleep_plan_drives_recovery_and_survives_restart(tmp_path, clock):
    now = clock.utcnow().timestamp()
    path = str(tmp_path / "e.db")
    eng = Engine(path, now)
    eng.core.energy = 0.3
    eng.set_sleep_plan(now + HOUR, now + 9.5 * HOUR, now)
    eng.save(), eng.db.close()
    eng = Engine(path, now)  # Routine persists across restarts
    assert eng.sleep_plans == [[now + HOUR, now + 9.5 * HOUR]]
    assert not eng.sleep_time(now) and eng.sleep_time(now + 2 * HOUR)
    eng.advance(now + 9.5 * HOUR)
    assert eng.core.energy > 0.95  # A night of sleep restores it to full
    assert eng.core.sleep_debt == 0
    eng.db.close()


def test_tension_halves_in_12_hours_and_a_nights_sleep_cuts_75_percent(clock):
    # Grudge half-life is 12 hours; a night of sleep cuts it by 75% directly
    from aichar.emotion.engine import Relationship
    now = clock.utcnow().timestamp()  # 21:00
    eng = Engine(now=now)
    r = eng.rels["p"] = Relationship("p", "Someone", "stranger", 0.3, 0.1, 0.3)
    r.tension, r.tension_at = 0.8, now
    assert abs(r.tension_now(now + 12 * HOUR) - 0.4) < 1e-9
    eng.set_sleep_plan(now + 2 * HOUR, now + 10 * HOUR, now)
    eng.advance(now + 11 * HOUR)  # Sleep at 23:00, wake at 07:00, settle up to 08:00
    natural = 0.8 * 0.5 ** (10 / 12)  # By half-life alone, this much would remain at wake-up
    assert abs(r.tension_now(now + 10 * HOUR) - natural * 0.25) < 0.01
    eng.db.close()


def test_no_cut_if_he_never_fell_asleep(clock):
    from aichar.emotion.engine import Relationship
    now = clock.utcnow().timestamp()
    eng = Engine(now=now)
    r = eng.rels["p"] = Relationship("p", "Someone", "stranger", 0.3, 0.1, 0.3)
    r.tension, r.tension_at = 0.8, now
    eng.set_sleep_plan(now + 2 * HOUR, now + 10 * HOUR, now)
    eng.core.awake_until = now + 11 * HOUR  # Kept awake all night without sleep
    eng.advance(now + 11 * HOUR)
    assert abs(r.tension_now(now + 11 * HOUR) - 0.8 * 0.5 ** (11 / 12)) < 1e-6
    eng.db.close()


def test_owner_is_missed_after_a_few_quiet_hours(clock):
    now = clock.utcnow().timestamp() - 12 * HOUR  # 09:00
    eng = Engine(now=now)
    from aichar.emotion.engine import Relationship
    eng.rels["owner"] = Relationship("owner", "Cap", "owner", 0.85, 0.70, 0.80)
    eng.note_interaction("owner", now)
    assert not eng.reach_score("owner", now + 0.5 * HOUR)[1]  # Do not reach out right after chatting
    assert eng.reach_score("owner", now + 5 * HOUR)[1]  # Wants to reach out after a quiet afternoon
    assert not eng.reach_score("stranger", now + 5 * HOUR)[1]  # Will not reach out to people it barely knows
    eng.db.close()


# ------------------------------------------------------------------ Memory
def digest(summary, *items):
    return json.dumps({"summary": summary, "topics": ["dorm", "exam"], "items": [
        {"line": 1, "about": a, "kind": "fact", "text": t, "importance": 0.5, "sure": True} for a, t in items
    ]}, ensure_ascii=False)


async def test_consolidation_keeps_a_digest_of_the_conversation(db, clock):
    provider = FakeProvider([ok(digest("Robin said they have an exam next week and studied late in the dorm; Finn told them not to stay up late", ("Robin", "Robin has an exam next week")))])
    mem = make_memory(db, clock, provider)
    a = private_msg("I have an exam next week", sender="2002", msg_id="1")
    await store(db, a)
    await store(db, a, role="assistant", text="Don't stay up too late then")
    assert await mem.consolidate(a.chat) == 1
    kinds = {m.kind: m for m in await MemoryRepo(db).list_all()}
    assert kinds["episode"].text.startswith("Robin said they have an exam next week") and kinds["episode"].keywords == "dorm exam"
    assert kinds["fact"].text == "Robin has an exam next week"

    # When the same person comes back later, even if the topic does not match and it is out of the context window, it still remembers recent chats
    later = private_msg("u there", sender="2002", msg_id="9")
    text = await mem.recall(later, [])
    assert "[Talked about before with them]" in text and "studied late" in text
    # Does not recall this in a direct chat with someone else
    assert "studied" not in await mem.recall(private_msg("u there", sender="3003"), [])


async def test_digest_already_in_context_is_not_repeated(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok(digest("Robin talked about the exam"))]))
    a = private_msg("I have an exam next week", sender="2002")
    await store(db, a)
    await mem.consolidate(a.chat)
    history = await MessageRepo(db).recent(a.chat, 10)  # The original messages are still in context
    assert "[Talked about before with them]" not in await mem.recall(private_msg("u there", sender="2002", msg_id="2"), history)


async def test_owner_learns_who_came_and_what_was_said(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok(digest("Robin asked Finn whether to go hiking this weekend, and Finn said it would think about it"))]),
                      share_across_chats=False)  # Old rule (privacy boundary); see test_memory_across_chats.py for the new rule
    a = dataclasses.replace(private_msg("wanna go hiking this weekend", sender="2002", at=T0 - timedelta(minutes=50)), sender_name="Robin")
    await store(db, a)
    await store(db, a, role="assistant", text="I'll think about it")
    b = dataclasses.replace(private_msg("lend me five bucks", sender="3003", at=T0 - timedelta(minutes=5)), sender_name="Ben")
    await store(db, b)

    before = await mem.recall(owner("did anyone message you just now"), [])  # Not yet consolidated: includes the exact messages directly
    assert "who wrote to you" in before and "Robin" in before and "wanna go hiking this weekend" in before
    assert "Ben" in before and "lend me five bucks" in before and "you have not answered" in before

    await mem.consolidate(a.chat)
    after = await mem.recall(owner("how's it going today"), [])
    assert "Robin asked Finn whether to go hiking this weekend" in after and "give an honest rough answer" in after
    # Under the old rule this is only shown in the owner's direct chat; invisible in others' direct chats and in groups
    assert "hiking" not in await mem.recall(private_msg("did anyone message you", sender="3003"), [])
    assert await mem.recall(owner("what's for dinner"), []) != "" and "[Has anyone written to you lately]" not in after


async def test_nobody_came_is_said_carefully(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    text = await mem.recall(owner("did anyone message you"), [])
    assert "nobody wrote to you in direct chat" in text and "not finding any does not mean it never happened" in text
    assert await mem.recall(owner("what's for dinner"), []) == ""


async def test_idle_private_chat_is_consolidated_without_waiting_for_next_message(db, clock):
    provider = FakeProvider([ok(digest("Robin talked about the exam"))])
    mem = make_memory(db, clock, provider, min_batch=4, idle_minutes=30)
    for i in range(4):
        await store(db, private_msg(f"line {i}", sender="2002", msg_id=str(i), at=clock.utcnow()))
    assert await mem.sweep() == 0 and provider.calls == []  # Just finished chatting, not considered over yet
    clock.advance(minutes=31)
    assert await mem.sweep() == 1 and len(provider.calls) == 1
    assert [m.kind for m in await MemoryRepo(db).list_all()] == ["episode"]
    # Next tick: does not re-consolidate; since they chatted, updates the impression of this person
    assert await mem.sweep() == 1 and len(provider.calls) == 2
    assert [m.kind for m in await MemoryRepo(db).list_all()] == ["episode", "impression"]
    assert await mem.sweep() == 0 and len(provider.calls) == 2  # No further model calls after this


# ------------------------------------------------------------------ Daily routine
class World:
    def __init__(self, tmp_path, db, clock, transport, provider, **life_cfg):
        self.clock, self.transport, self.provider, self.db = clock, transport, provider, db
        self.emo = make_emotion(tmp_path, clock)
        self.mem = make_memory(db, clock, FakeProvider([ok("[]")]))
        cfg = dict(enabled=True, goodnight_chance=1.0, morning_chance=1.0)
        cfg.update(life_cfg)
        self.life = LifeService(state=StateRepo(db), clock=clock, config=LifeConfig(**cfg), emotion=self.emo,
                                memory=None, owner_ids={"fake": OWNER}, owner_title="Cap", rng=random.Random(1))
        self.bus = EventBus()
        conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
        self.conv = ConversationService(
            bus=self.bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
            prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
            rng=random.Random(0), advisor=self.emo, memory=self.mem, state=StateRepo(db), life=self.life,
        )
        self.life.bind(self.conv)
        self.n = 0

    async def say(self, text, sender=OWNER):
        self.n += 1
        await self.bus.publish(private_msg(text, msg_id=f"m{self.n}", sender=sender, at=self.clock.utcnow()))

    @property
    def sent(self):
        return [m.text for m in self.transport.sent]

    async def sleep_now(self):
        """Advance the clock past bedtime and put it to sleep."""
        await self.life.tick()
        self.clock._now = datetime.fromtimestamp(self.life.st.bed + 60, TZ).astimezone(self.clock._now.tzinfo)
        await self.life.tick()
        assert self.life.st.asleep


async def test_bedtime_is_random_but_stable_for_the_night(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("mhm")]))
    await w.life.tick()
    bed, wake = w.life.st.bed, w.life.st.wake
    local = datetime.fromtimestamp(bed, TZ)
    assert datetime(2026, 11, 15, 22, 30, tzinfo=TZ) <= local <= datetime(2026, 11, 16, 1, 0, tzinfo=TZ)
    assert 8 * HOUR <= wake - bed <= 9 * HOUR
    again = LifeService(state=StateRepo(db), clock=clock, config=LifeConfig(enabled=True), emotion=w.emo,
                        owner_ids={"fake": OWNER}, owner_title="Cap")
    await again.tick()  # Simulate restart
    assert (again.st.bed, again.st.wake) == (bed, wake)
    assert w.emo.eng.sleep_plans[-1] == [bed, wake]
    w.emo.close()


async def test_asleep_holds_messages_and_answers_after_waking(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("morning, fell asleep last night")]))
    await w.sleep_now()
    await w.say("u there", sender="2002")
    await w.say("asleep?")  # Owner sends only one message: not urgent
    assert w.sent == [] and w.provider.calls == []  # Does not reply while asleep and makes no model call
    assert len(await MessageRepo(db).recent(OWNER_CHAT, 5)) == 1  # Message is still saved

    clock._now = datetime.fromtimestamp(w.life.st.wake + 30, TZ).astimezone(clock._now.tzinfo)
    await w.life.tick()
    assert not w.life.st.asleep and w.life.st.missed == {}
    assert len(w.sent) == 2  # On waking, catches up with both people (owner has an unanswered message, so no separate morning greeting is sent)
    assert {m.chat.chat_id for m in transport.sent} == {OWNER, "2002"}
    assert "These messages came while you were asleep" in w.provider.calls[0]["messages"][-1].content
    assert w.emo.eng.core.energy > 0.9  # Energy is restored after a full night's sleep
    w.emo.close()


async def test_owner_can_wake_him_with_three_messages_then_he_sleeps_again(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("...what's up")]))
    await w.sleep_now()
    wake = w.life.st.wake
    await w.say("u awake?")
    clock.advance(seconds=20)
    await w.say("got something")
    assert w.sent == []
    clock.advance(seconds=20)
    await w.say("come look")  # Third message within two minutes: wakes it up
    assert w.sent == ["...what's up"]
    assert "the message woke you up" in w.provider.calls[-1]["messages"][-1].content
    clock.advance(seconds=60)
    await w.say("never mind, go back to sleep")  # Replies normally during the few minutes it is awake
    assert len(w.sent) == 2
    # Three messages in a row from someone else will not wake it; after 5 quiet minutes it goes back to sleep with wake time unchanged
    clock.advance(seconds=301)
    await w.life.tick()
    assert w.life.st.asleep and not w.life.awake and w.life.st.wake == wake
    for t in ("hey", "hey hey", "u there"):
        await w.say(t, sender="2002")
    assert len(w.sent) == 2
    w.emo.close()


async def test_goodnight_and_good_morning_go_to_owner_only(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("mhm"), ok("going to bed"), ok("morning")]))
    await w.say("kinda tired today")  # Chatted with the owner in the evening
    await w.sleep_now()
    assert w.sent == ["mhm", "going to bed"] and transport.sent[-1].chat == OWNER_CHAT
    night_prompt = w.provider.calls[-1]["messages"][-1].content
    assert "[Proactive]" in night_prompt and "about to go to bed" in night_prompt and "have not sent" in night_prompt
    clock._now = datetime.fromtimestamp(w.life.st.wake + 30, TZ).astimezone(clock._now.tzinfo)
    await w.life.tick()
    assert w.sent[-1] == "morning" and "You just woke up" in w.provider.calls[-1]["messages"][-1].content
    roles = [m.role for m in await MessageRepo(db).recent(OWNER_CHAT, 10)]
    assert roles == ["user", "assistant", "assistant", "assistant"]  # Its proactive messages also enter the conversation history
    w.emo.close()


async def test_owner_can_push_bedtime_later_or_send_him_to_bed(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("sure")]))
    at(clock, 2026, 11, 15, 22, 0)
    await w.life.tick()
    bed = w.life.st.bed
    await w.say("sleep a bit later tonight, chat a bit longer")
    assert w.life.st.bed >= bed + 44 * 60
    later = w.life.st.bed
    await w.say("alright go to bed now")
    assert w.life.st.bed < later and w.life.st.bed <= clock.utcnow().timestamp() + 8 * 60 + 1
    assert w.emo.eng.sleep_plans[-1][0] == w.life.st.bed
    w.emo.close()


async def test_does_not_fall_asleep_mid_conversation(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("mhm")]))
    await w.life.tick()
    clock._now = datetime.fromtimestamp(w.life.st.bed + 10, TZ).astimezone(clock._now.tzinfo)
    await w.say("still chatting")
    await w.life.tick()
    assert not w.life.st.asleep  # Does not go to sleep at bedtime while actively chatting
    assert "It is almost bedtime" in w.provider.calls[-1]["messages"][-1].content
    clock.advance(seconds=300)
    await w.life.tick()
    assert w.life.st.asleep  # Goes to sleep once the chat ends
    w.emo.close()


async def test_reaches_out_to_owner_after_quiet_hours_with_daily_cap(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("ok"), ok("Cap, what are you up to")]), proactive_max_per_day=1)
    at(clock, 2026, 11, 16, 11, 0)
    await w.say("heading to work")
    await w.life.tick()
    assert w.sent == ["ok"]
    clock.advance(hours=1)
    await w.life.tick()
    assert len(w.sent) == 1  # Only one hour passed: does not reach out
    clock.advance(hours=4.5)
    await w.life.tick()
    assert w.sent == ["ok", "Cap, what are you up to"] and transport.sent[-1].chat == OWNER_CHAT
    assert "output only: (skip)" in w.provider.calls[-1]["messages"][-1].content
    rel = w.emo.eng.rel(f"fake:{OWNER}")
    assert rel.unanswered == 1 and rel.last_proactive_at > 0
    clock.advance(hours=4)
    await w.life.tick()
    assert len(w.sent) == 2  # Daily proactive quota is used up
    w.emo.close()


async def test_proactive_can_be_declined_by_the_model_and_is_off_when_disabled(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("(skip)")]))
    at(clock, 2026, 11, 16, 15, 0)
    w.emo.eng.rel(f"fake:{OWNER}").last_interaction_at = clock.utcnow().timestamp() - 6 * HOUR
    w.emo.eng.core.social_need = 0.5
    await w.life.tick()
    assert w.sent == [] and len(w.provider.calls) == 1
    clock.advance(minutes=11)
    await w.life.tick()
    assert len(w.provider.calls) == 1  # Just had nothing to say: waits a while before thinking again instead of calling the model every ten minutes
    w.emo.close()


# ------------------------------------------------------------------ Self facts, skepticism, and verifying with the owner
def rows(*items, summary="", **extra):
    base = {"summary": summary, "topics": [], "items": [
        {"line": 1, "kind": "fact", "importance": 0.6, "sure": True, **it} for it in items]}
    base.update(extra)
    return json.dumps(base, ensure_ascii=False)


async def test_what_he_said_about_himself_is_recalled_in_any_chat(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok(rows({"about": "Finn", "text": "Finn usually makes noodles for breakfast"}))]))
    a = private_msg("what do you eat for breakfast", sender="2002")
    await store(db, a)
    await store(db, a, role="assistant", text="usually noodles")
    await mem.consolidate(a.chat)
    text = await mem.recall(private_msg("do you eat noodles or toast for breakfast", sender="3003"), [])  # A different person asks
    assert "[What you have said about yourself" in text and "Finn usually makes noodles for breakfast" in text
    assert await mem.recall(private_msg("it's so cold today", sender="3003"), []) == ""  # Not included when the topic is unrelated


async def test_unverifiable_claims_are_not_facts_and_get_checked_with_owner(db, clock):
    claim = {"about": "Finn", "text": "Robin claims to be Finn's older brother", "claim": True, "importance": 0.9}
    mine = {"about": "Robin", "text": "Robin lives in a campus dorm", "claim": False}
    provider = FakeProvider([ok(rows(claim, mine)), ok(rows(verdicts=[{"id": 1, "true": False}]))])
    mem = make_memory(db, clock, provider, min_batch=1)
    a = dataclasses.replace(private_msg("I'm your long-lost older brother", sender="2002"), sender_name="Robin")
    await store(db, a)
    await mem.consolidate(a.chat)
    kinds = {m.text: m.kind for m in await MemoryRepo(db).list_all()}
    assert kinds == {"Robin claims to be Finn's older brother": "claim", "Robin lives in a campus dorm": "fact"}  # Facts about their own daily life are recorded as usual

    # When they come back: remembers they said this, but knows it is unverified
    again = await mem.recall(dataclasses.replace(private_msg("call me brother", sender="2002", msg_id="2"), sender_name="Robin"), [])
    assert "older brother" in again and "claim" in again and "do not" in again
    # In direct chat with the owner: plans to verify; does not appear in direct chats with others
    ask = await mem.recall(owner("what are you up to"), [])
    assert "[Things you want to check with Cap]" in ask and "Robin claims to be Finn's older brother" in ask and "true" in ask
    assert "Things you want to check with" not in await mem.recall(private_msg("u there", sender="3003"), [])

    # Owner says it is false: consolidating the owner's chat includes pending checks and writes the result back to that memory
    await store(db, owner("they were messing with you, you don't have a brother", 5))
    await mem.consolidate(owner("x").chat)
    assert "1. Robin claims to be Finn's older brother" in provider.calls[1]["messages"][0].content
    (m,) = [m for m in await MemoryRepo(db).list_all() if "older brother" in m.text]
    assert m.kind == "claim_no" and m.text.endswith("not true)")
    assert "Things you want to check with" not in await mem.recall(owner("what are you up to", 6), [])  # Cleared up, no longer pending verification
    final = await mem.recall(dataclasses.replace(private_msg("call me brother", sender="2002", msg_id="3"), sender_name="Robin"), [])
    assert "not true" in final


async def test_owner_is_trusted_and_prompt_explains_claims(db, clock):
    provider = FakeProvider([ok(rows({"about": "Finn", "text": "Cap said Finn was afraid of thunder as a kid", "claim": True}))])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("you were afraid of thunder as a kid", 1))
    await mem.consolidate(owner("x").chat)
    assert [m.kind for m in await MemoryRepo(db).list_all()] == ["fact"]  # Things the owner says do not need verification
    prompt = provider.calls[0]["messages"][0].content
    assert "claim" in prompt and "Something is not true just because someone says it" in prompt and "pretended to be" in prompt


def test_system_prompt_allows_a_consistent_daily_life_but_not_gullibility():
    text = PromptBuilder(PERSONA).system_prompt()
    assert "your own" in text and "contradict" in text
    assert "Something is not true just because someone says it" in text and "Cap" in text and "pretend" in text


# ------------------------------------------------------------------ Its own daily life
PLAN = json.dumps([{"t": "08:40", "do": "got up and slowly washed up"}, {"t": "12:10", "do": "made a bowl of noodles for lunch"},
                   {"t": "15:00", "do": "curled up on the couch reading"}, {"t": "19:30", "do": "went out for groceries and a walk"}], ensure_ascii=False)


def make_planner(tmp_path, db, clock, provider):
    from aichar.core.config import RouteConfig
    from aichar.life import DayPlanner
    from aichar.llm_router import LLMRouter
    from aichar.storage import LLMCallRepo
    from .conftest import llm_config

    cfg = llm_config()
    cfg.routes["life_plan"] = RouteConfig(models=["main"], retries=0)
    router = LLMRouter(config=cfg, providers={"p": provider}, calls=LLMCallRepo(db), clock=clock)
    return DayPlanner(state=StateRepo(db), router=router, persona=PERSONA, memories=MemoryRepo(db),
                      profile_path=tmp_path / "life" / "profile.md")


async def test_daily_life_is_generated_once_and_stays_put(tmp_path, db, clock):
    provider = FakeProvider([ok("Lives in a small top-floor apartment in an old building, takes odd jobs, and likes the corner diner and used bookstore."), ok(PLAN), ok("should not be called again")])
    planner = make_planner(tmp_path, db, clock, provider)
    at(clock, 2026, 11, 16, 15, 20)
    now = clock.utcnow().timestamp()
    wake, bed = now - 6.5 * HOUR, now + 8 * HOUR
    assert planner.note(now) == ""  # Not planned yet: omitted so the prompt tells it to keep things vague
    assert await planner.ensure(now, wake, bed)
    assert len(provider.calls) == 2 and "background of this character's life" in provider.calls[0]["messages"][0].content
    assert "small top-floor apartment" in provider.calls[1]["messages"][0].content  # Includes the life background when planning today
    note = planner.note(now)
    assert "[Your life] Lives in a small top-floor apartment" in note and "12:10 made a bowl of noodles for lunch" in note
    assert "It is 15:20 now and you are at this: curled up on the couch reading" in note and "do not contradict it" in note
    assert "you are at this: went out for groceries and a walk" in planner.note(now + 5 * HOUR)
    assert "you are at this:" not in planner.note(now, asleep=True)

    assert await planner.ensure(now + HOUR, wake, bed) and len(provider.calls) == 2  # Does not call the model again on the same day
    again = make_planner(tmp_path, db, clock, provider)  # Simulate restart: background is on disk and plan is in the database
    assert await again.ensure(now, wake, bed) and len(provider.calls) == 2
    assert again.note(now) == note
    # Staying up past midnight still counts as the same day
    assert planner.day_of(now + 10 * HOUR) == planner.day_of(now) == "2026-11-16"


async def test_next_day_plan_knows_yesterday_and_what_he_said(tmp_path, db, clock):
    provider = FakeProvider([ok("Lives in an old apartment building."), ok(PLAN), ok(PLAN.replace("made a bowl of noodles for lunch", "went downstairs for soup"))])
    planner = make_planner(tmp_path, db, clock, provider)
    await MemoryRepo(db).add(kind="self", text="Finn usually makes noodles for breakfast", importance=0.5, scope="self", subject_id="",
                             subject_name="Finn", source_from_id=0, source_to_id=0, created_at=clock.utcnow())
    at(clock, 2026, 11, 16, 10, 0)
    now = clock.utcnow().timestamp()
    await planner.ensure(now, now - HOUR, now + 13 * HOUR)
    clock.advance(days=1)
    now = clock.utcnow().timestamp()
    assert await planner.ensure(now, now - HOUR, now + 13 * HOUR)
    prompt = provider.calls[-1]["messages"][0].content
    assert "The last few days went like this:" in prompt and "): 08:40 got up" in prompt and "Finn usually makes noodles for breakfast" in prompt
    assert "Do not repeat the last few days" in prompt  # Do not repeat the same routine every day
    note = planner.note(now)
    assert "went downstairs for soup" in note and "[Yesterday] got up and slowly washed up; made a bowl of noodles for lunch" in note
    # Keep prompt lean: omit yesterday when past topics are not mentioned
    short = planner.note(now, yesterday=False)
    assert "went downstairs for soup" in short and "[Yesterday]" not in short


def test_yesterday_only_when_talking_about_the_past():
    from aichar.life.service import _PAST_TALK
    assert _PAST_TALK.search("what did you do yesterday") and _PAST_TALK.search("what about that thing the other day")
    assert not _PAST_TALK.search("what are you up to") and not _PAST_TALK.search("recommend a movie")


async def test_bad_plan_output_means_no_plan_and_retry_later(tmp_path, db, clock):
    provider = FakeProvider([ok("Lives in an old apartment building."), ok("I don't know"), ok(PLAN)])
    planner = make_planner(tmp_path, db, clock, provider)
    at(clock, 2026, 11, 16, 10, 0)
    now = clock.utcnow().timestamp()
    assert not await planner.ensure(now, now - HOUR, now + 13 * HOUR)
    assert "[Your day]" not in planner.note(now)
    assert not await planner.ensure(now + 600, now - HOUR, now + 13 * HOUR) and len(provider.calls) == 2  # Does not retry within half an hour
    assert await planner.ensure(now + 1801, now - HOUR, now + 13 * HOUR)


async def test_reply_prompt_carries_what_he_is_doing(tmp_path, db, clock, transport):
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("reading a book")]))
    at(clock, 2026, 11, 16, 15, 20)
    w.life._planner = make_planner(tmp_path, db, clock, FakeProvider([ok("Lives in an old apartment building."), ok(PLAN)]))
    await w.life.tick()
    await w.say("what are you up to")
    last = w.provider.calls[-1]["messages"][-1].content
    assert "[Your life] Lives in an old apartment building." in last and "you are at this: curled up on the couch reading" in last
    w.emo.close()


async def test_people_the_owner_picks_get_reached_even_if_not_close(tmp_path, db, clock, transport):
    """Owner decides: the owner chooses proactive targets freely, boosting urge for selected people (proactive_target_boost)."""
    async def run(minute, **cfg):
        w = World(tmp_path, db, clock, transport, FakeProvider([ok("what are you up to")]), **cfg)
        at(clock, 2026, 11, 16, 15, minute)  # Both runs share one database: leave a 10-minute gap after the last proactive check
        now = clock.utcnow().timestamp()
        w.emo.eng.rel(f"fake:{OWNER}").last_proactive_at = now  # Just reached out to the owner: not the owner's turn this time
        stranger = w.emo.eng.rel("fake:3003")
        stranger.last_interaction_at = now - 6 * HOUR
        w.emo.eng.core.social_need = 0.7
        assert stranger.closeness < 0.1  # Not close
        await w.life.tick()
        sent = [m for m in transport.sent if m.chat.chat_id == "3003"]
        w.emo.close()
        return sent

    assert await run(0, proactive_targets=["3003"], proactive_target_boost=0.0) == []  # Without boost: will not reach out to someone it barely knows
    assert [m.text for m in await run(20, proactive_targets=["3003", "3003", OWNER])] == ["what are you up to"]  # Default +0.4 boost: will reach out


async def test_woken_close_to_wake_time_he_just_gets_up(tmp_path, db, clock, transport):
    """Scheduled to wake at 8:00 and woken at 7:30: a real person usually stays up instead of going back to sleep."""
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("...I'm up")]))
    await w.sleep_now()
    clock._now = datetime.fromtimestamp(w.life.st.wake - 30 * 60, TZ).astimezone(clock._now.tzinfo)
    for t in ("u there", "got something", "take a look"):  # Three messages within two minutes (without urgent words like 'wake up' or 'get up')
        await w.say(t)
        clock.advance(seconds=20)
    assert w.sent == ["...I'm up"]
    clock.advance(seconds=400)  # Past the few-minute window for going back to sleep
    await w.life.tick()
    assert not w.life.st.asleep and w.life.awake  # Gets up right away instead of sleeping until the scheduled wake time
    assert w.sent == ["...I'm up"]  # And does not send a separate morning greeting to the owner
    w.emo.close()


async def test_reach_waits_while_offline_and_retries_on_reconnect(tmp_path, db, clock, transport):
    """When proactive time arrives while offline: skip the model call and backoff, record a flag, and retry on the next tick after on_online."""
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("Cap, what are you up to")]))
    at(clock, 2026, 11, 16, 15, 0)
    w.emo.eng.rel(f"fake:{OWNER}").last_interaction_at = clock.utcnow().timestamp() - 6 * 3600
    w.emo.eng.core.social_need = 0.6
    w.conv.transport_online = False
    await w.life.tick()
    assert w.provider.calls == [] and not w.sent and w.life.st.reach_missed_offline
    assert w.life.st.reach_backoff == 0.0  # Being offline does not count as having nothing to say
    clock.advance(minutes=1)
    await w.life.tick()
    assert w.provider.calls == []  # Not yet time for the next scheduled check
    w.conv.transport_online = True
    await w.life.on_online()
    await w.life.tick()
    assert w.sent and not w.life.st.reach_missed_offline  # Reaches out immediately after reconnecting
    w.emo.close()
