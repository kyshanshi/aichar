"""How the emotion engine is wired in. The engine's own maths is not checked here, only the wiring."""
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

import pytest

from aichar.character import PromptBuilder, load_persona
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig, EmotionConfig, RouteConfig
from aichar.emotion import EmotionService
from aichar.emotion.appraise import lexicon_hits, needs_model, parse_model_appraisal
from aichar.emotion.service import person_id
from aichar.event_bus import EventBus
from aichar.llm_router import LLMError, LLMRouter
from aichar.storage import LLMCallRepo, MessageRepo

from .conftest import TZ, FakeProvider, llm_config, ok, private_msg

ROOT = Path(__file__).resolve().parents[1]
OWNER = "1001"
OWNER_PID = person_id("fake", OWNER)


def make_router(db, clock, provider, with_appraise=True) -> LLMRouter:
    cfg = llm_config()
    if with_appraise:
        cfg.routes["emotion_appraise"] = RouteConfig(models=["main"], retries=0)
    return LLMRouter(config=cfg, providers={"p": provider}, calls=LLMCallRepo(db), clock=clock)


def make_emotion(tmp_path, clock, router=None, mode="on", name="e.db") -> EmotionService:
    return EmotionService(
        db_path=str(tmp_path / name), clock=clock, owner_ids={"fake": OWNER}, owner_name="Boss", router=router, mode=mode,
    )


def owner_msg(text, msg_id="1"):
    return private_msg(text, msg_id=msg_id, sender=OWNER)


async def test_owner_starts_close_and_strangers_start_from_zero(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    a = await emo.assess(owner_msg("you there?"))
    b = await emo.assess(private_msg("hello", sender="2002"))
    assert "Boss: you know each other very well and are close" in a.situation
    assert "Robin: a stranger" in b.situation
    assert a.reply and b.reply  # said directly to it: at least a short answer
    assert emo.eng.rel(OWNER_PID).role == "owner"
    emo.close()


async def test_clear_criticism_from_stranger_uses_rule_not_model(tmp_path, db, clock):
    provider = FakeProvider([ok("should not be called")])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider))
    await emo.assess(private_msg("you're useless", sender="2002"))
    assert provider.calls == []  # a clear short remark from someone it hardly knows: word list and rules, no cost
    assert [e.label for e in emo.eng.episodes] == ["annoyed"]  # someone it hardly knows -> annoyed, not hurt
    assert emo.eng.episodes[0].cause == "Robin criticised something"  # the cause is a short summary, not a slice of the original words
    emo.close()


async def test_criticism_from_someone_close_is_judged_by_model(tmp_path, db, clock):
    verdict = json.dumps({"type": "criticism", "desirability": -0.7, "importance": 0.7, "unexpected": 0.5,
                          "boundary": False, "topics": ["notes"], "confidence": 0.85, "summary": "Boss said the notes are a mess"},
                         ensure_ascii=False)
    provider = FakeProvider([ok(verdict)])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider))
    first = await emo.assess(owner_msg("you there?", "1"))
    clock.advance(seconds=60)
    advice = await emo.assess(owner_msg("your notes are such a mess", "2"))
    assert len(provider.calls) == 1  # something negative from someone close: the model decides
    ep = emo.eng.episodes[0]
    assert (ep.label, ep.cause) == ("hurt", "Boss said the notes are a mess")
    # as in the engine's design scenario: criticism from someone close takes it from "Normal" to "Brief", and the score of the previous message does not pull it back
    assert "Normal:" in first.situation
    assert "Brief:" in advice.situation and "still feels a bit sore" in advice.situation and "will not admit to caring" in advice.situation
    emo.close()


async def test_close_criticism_falls_back_to_rule_when_model_gives_nothing(tmp_path, db, clock):
    provider = FakeProvider([LLMError("503", retryable=True)])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider))
    advice = await emo.assess(owner_msg("your notes are such a mess"))
    ep = emo.eng.episodes[0]
    assert (ep.label, ep.cause) == ("hurt", "Boss criticised something") and "hurt (" in advice.situation
    emo.close()


async def test_stance_hint_disappears_once_the_feeling_has_faded(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)  # no model: rules only
    a = await emo.assess(owner_msg("your notes are such a mess", "1"))
    assert "will not admit to caring" in a.situation
    clock.advance(hours=6)
    b = await emo.assess(owner_msg("what are you doing", "2"))
    assert "hurt (" not in b.situation and "will not admit to caring" not in b.situation  # the feeling faded, so the hint is gone too
    emo.close()


async def test_apology_is_not_described_as_being_praised(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    a = await emo.assess(owner_msg("I'm sorry"))
    assert "praise" not in a.situation and "Boss apologised" in a.situation
    emo.close()


async def test_plain_message_creates_no_event_and_no_model_call(tmp_path, db, clock):
    provider = FakeProvider([ok("should not be called")])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider))
    await emo.assess(owner_msg("what's for dinner"))
    assert provider.calls == [] and emo.eng.episodes == []
    assert emo.eng.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
    emo.close()


async def test_ambiguous_message_goes_to_model(tmp_path, db, clock):
    verdict = json.dumps({"type": "tease", "desirability": -0.1, "importance": 0.2, "unexpected": 0.2,
                          "boundary": False, "topics": [], "confidence": 0.7})
    provider = FakeProvider([ok(f"sure, here is the result: {verdict}")])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider))
    await emo.assess(owner_msg("wow so smart haha"))  # "smart" and "haha" together may be sarcasm: the model decides
    assert len(provider.calls) == 1
    assert "wow so smart haha" in provider.calls[0]["messages"][0].content
    row = emo.eng.db.execute("SELECT type, judged_by FROM events").fetchone()
    assert tuple(row) == ("tease", "llm")
    emo.close()


@pytest.mark.parametrize("bad", ["I don't know", "{not json}", ""])
async def test_unparseable_or_failed_appraisal_means_no_reaction(tmp_path, db, clock, bad):
    provider = FakeProvider([ok(bad) if bad else LLMError("503", retryable=True)])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider))
    advice = await emo.assess(owner_msg("wow so smart haha"))
    assert emo.eng.episodes == [] and advice.reply  # better no reaction than a wrong one; the reply goes out as usual
    emo.close()


async def test_no_appraise_route_means_model_is_never_called(tmp_path, db, clock):
    provider = FakeProvider([ok("x")])
    emo = make_emotion(tmp_path, clock, make_router(db, clock, provider, with_appraise=False))
    await emo.assess(owner_msg("wow so smart haha"))
    assert provider.calls == []
    emo.close()


async def test_emotion_fades_with_time_and_survives_restart(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    await emo.assess(owner_msg("your notes are such a mess"))
    t0 = clock.utcnow().timestamp()
    hurt0 = emo.eng.episodes[0].intensity(t0)
    emo.close()

    clock.advance(hours=3)  # switched off for 3 hours
    emo2 = make_emotion(tmp_path, clock)  # "restart": same database file
    now = clock.utcnow().timestamp()
    assert [e.label for e in emo2.eng.episodes] == ["hurt"]
    assert 0 < emo2.eng.episodes[0].intensity(now) < hurt0  # still there, but weaker
    assert emo2.eng.core.updated_at == now  # the time switched off has been accounted for
    emo2.close()

    clock.advance(days=30)  # switched off for a month
    emo3 = make_emotion(tmp_path, clock)
    assert emo3.eng.episodes == []  # long over
    assert emo3.eng.core.social_need <= 0.5  # after a long time off it does not rush to find company
    assert emo3.eng.rel(OWNER_PID).familiarity == pytest.approx(0.85, abs=0.01)  # the relationship is still there
    emo3.close()


async def test_apology_repairs(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    await emo.assess(owner_msg("your notes are such a mess", "1"))
    now = clock.utcnow().timestamp()
    hurt_before = emo.eng.episodes[0].intensity(now)
    tension_before = emo.eng.rel(OWNER_PID).tension_now(now)
    clock.advance(minutes=20)
    await emo.assess(owner_msg("I'm sorry", "2"))
    now = clock.utcnow().timestamp()
    hurt = next(e for e in emo.eng.episodes if e.label == "hurt")
    assert hurt.intensity(now) < hurt_before
    assert emo.eng.rel(OWNER_PID).tension_now(now) < tension_before
    emo.close()


async def test_chatting_costs_energy_and_social_battery(tmp_path, clock):
    emo = make_emotion(tmp_path, clock)
    e0, s0 = emo.eng.core.energy, emo.eng.core.social_need
    for i in range(20):
        m = private_msg(f"line {i}", msg_id=str(i), sender="2002")  # people it hardly knows cost more energy
        await emo.assess(m)
        await emo.after_reply(m, "mm" * 50)
        clock.advance(seconds=60)
    assert emo.eng.core.energy < e0 and emo.eng.core.social_need < s0
    # Twenty minutes of ordinary chat do not wear it out completely; only rounds really sent count as interaction.
    assert emo.eng.core.mode == "normal"
    assert emo.eng.rel(person_id("fake", "2002")).interaction_count == 20
    emo.close()


async def test_observe_mode_records_but_does_not_influence(tmp_path, clock):
    emo = make_emotion(tmp_path, clock, mode="observe")
    advice = await emo.assess(owner_msg("your notes are such a mess"))
    assert advice.reply and advice.situation == ""
    assert [e.label for e in emo.eng.episodes] == ["hurt"]  # computed as usual
    emo.close()


# ---- together with the reply flow ----

PERSONA = load_persona(ROOT / "config" / "persona.example.yaml").model_copy(update={"owner_title": "Boss"})


def make_conversation(db, clock, transport, provider, advisor):
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
        rng=random.Random(0), advisor=advisor,
    )
    return bus


async def test_state_is_appended_after_the_message_and_system_prompt_stays_fixed(tmp_path, db, clock, transport):
    provider = FakeProvider([ok("oh")])
    emo = make_emotion(tmp_path, clock)
    bus = make_conversation(db, clock, transport, provider, emo)
    await bus.publish(owner_msg("you there?", "1"))
    await bus.publish(owner_msg("your notes are such a mess", "2"))
    first, second = (c["messages"] for c in provider.calls)
    assert first[0].content == second[0].content  # the state stays out of the system prompt, so the cache is not affected
    last = second[-1].content
    assert last.startswith("your notes are such a mess\n\n[Current situation]")
    assert "[How Finn feels]" in last and "hurt (" in last and "[How to reply this time]" in last
    # history keeps the original words, without the state
    assert [m.text for m in await MessageRepo(db).recent(owner_msg("x").chat, 10)][0] == "you there?"
    assert emo.eng.core.energy < 0.8  # replying cost some energy
    emo.close()


async def test_broken_advisor_never_blocks_a_reply(db, clock, transport):
    class Broken:
        async def assess(self, msg, context=""):
            raise RuntimeError("the engine blew up")

        async def after_reply(self, msg, text):
            raise RuntimeError("it blew up again")

    provider = FakeProvider([ok("here")])
    bus = make_conversation(db, clock, transport, provider, Broken())
    await bus.publish(owner_msg("you there?"))
    assert [m.text for m in transport.sent] == ["here"]
    assert "[How Finn feels]" not in provider.calls[0]["messages"][-1].content


async def test_advisor_can_say_do_not_reply(db, clock, transport):
    from aichar.conversation.advisor import Advice

    class Silent:
        async def assess(self, msg, context=""):
            return Advice(reply=False)

        async def after_reply(self, msg, text):
            raise AssertionError("must not be called when there was no reply")

    provider = FakeProvider([ok("should not be sent")])
    bus = make_conversation(db, clock, transport, provider, Silent())
    await bus.publish(owner_msg("you there?"))
    assert transport.sent == [] and provider.calls == []


# ---- small parts ----

def test_lexicon_and_model_gate():
    assert lexicon_hits("what time is it") == []
    hits = lexicon_hits("you're amazing")
    assert hits == [("praise", 0.6)] and not needs_model("you're amazing", hits)
    assert needs_model("you're amazing?", lexicon_hits("you're amazing?"))  # a question mark: may be meant the other way round
    assert needs_model("thanks, but this is terrible", lexicon_hits("thanks, but this is terrible"))  # praise and criticism at once
    bad = lexicon_hits("you're useless")
    assert not needs_model("you're useless", bad, closeness=0.1)  # someone it hardly knows: rules decide
    assert needs_model("you're useless", bad, closeness=0.7)      # someone close: the model decides
    assert not needs_model("you're amazing", hits, closeness=0.7)  # not needed for praise


def test_parse_model_appraisal_clamps_and_rejects_garbage():
    ev = parse_model_appraisal('{"type":"praise","desirability":0.5,"importance":0.5,"confidence":5,"topics":["a","b","c","d"]}', "p", "Robin")
    assert ev.summary == "Robin gave praise"  # template used when the model gives no summary
    assert ev.confidence == 0.9 and ev.ap.topics == ("a", "b", "c") and ev.judged_by == "llm"
    assert parse_model_appraisal('{"type":"praise"}', "p", "x") is None  # a required field is missing


def test_relayed_insult_is_not_held_against_the_messenger():
    # the owner passes on "someone says you get lost everywhere" and the grudge used to land on the owner
    from aichar.emotion.engine import Engine
    raw = ('{"type":"insult","desirability":-0.6,"importance":0.5,"confidence":0.8,"relayed":true,'
           '"summary":"Cap passed on that I get lost everywhere"}')
    ev = parse_model_appraisal(raw, "owner", "Cap")
    assert ev.actor == "" and "Cap" not in ev.summary
    eng = Engine(now=1_000_000.0)
    eng.rel("owner")
    eng.apply_event(ev, 1_000_000.0)
    assert eng.rel("owner").tension_now(1_000_000.0) == 0.0  # no grudge against the messenger
    eng.db.close()
    own = parse_model_appraisal(raw.replace('"relayed":true', '"relayed":false'), "owner", "Cap")
    assert own.actor == "owner"  # their own insults count as usual
    assert needs_model("someone said you're dumb", lexicon_hits("someone said you're dumb"))  # short retold remarks also go to the model, to sort out who said it


def test_yaml_unquoted_on_off_is_accepted():
    assert EmotionConfig(mode=True).mode == "on" and EmotionConfig(mode=False).mode == "off"
    assert EmotionConfig(mode="observe").mode == "observe"


# ------------------------------------------------------------------ the model judges every message (appraise_all)
async def test_appraise_all_sends_every_directed_message_to_the_model(tmp_path, db, clock):
    import dataclasses
    from aichar.core.events import ChatRef
    good = json.dumps({"type": "share", "desirability": 0.7, "importance": 0.6, "unexpected": 0.4, "boundary": False,
                       "topics": ["Catan"], "confidence": 0.8, "summary": "Boss won the cup"})
    plain = json.dumps({"type": "other", "desirability": 0.0, "importance": 0.1, "unexpected": 0.1, "boundary": False,
                        "topics": [], "confidence": 0.8})
    provider = FakeProvider([ok(good), ok(plain)])
    emo = EmotionService(db_path=str(tmp_path / "e.db"), clock=clock, owner_ids={"fake": OWNER}, owner_name="Boss",
                         router=make_router(db, clock, provider), mode="on", appraise_all=True)
    await emo.assess(owner_msg("I finished the game!", "1"))  # nothing from the word list in it
    assert len(provider.calls) == 1 and "I finished the game!" in provider.calls[0]["messages"][0].content
    assert [e.cause for e in emo.eng.episodes] == ["Boss won the cup"]  # a feeling came up
    await emo.assess(owner_msg("what's for dinner", "2"))
    assert len(provider.calls) == 2 and len(emo.eng.episodes) == 1  # ordinary talk is judged too but makes no waves
    group = dataclasses.replace(private_msg("so hot today", msg_id="3", sender="2002"),
                                chat=ChatRef("fake", "group", "9"), mentioned_me=False)
    await emo.assess(group)
    assert len(provider.calls) == 2  # not said to it in a group: not judged
    emo.close()


async def test_appraise_all_skips_neutral_and_passes_context(tmp_path, db, clock):
    plain = json.dumps({"type": "other", "desirability": 0.05, "importance": 0.1, "unexpected": 0.1, "boundary": False,
                        "topics": [], "confidence": 0.8})
    provider = FakeProvider([ok(plain)])
    emo = EmotionService(db_path=str(tmp_path / "e.db"), clock=clock, owner_ids={"fake": OWNER}, owner_name="Boss",
                         router=make_router(db, clock, provider), mode="on", appraise_all=True)
    await emo.assess(owner_msg("with claws that sharp"), context="Boss: can you wear gloves?\nFinn: I could")
    assert "Boss: can you wear gloves?" in provider.calls[0]["messages"][0].content
    assert emo.eng.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0  # ordinary talk: not recorded, no habituation
    emo.close()


async def test_tease_is_pointed_out_even_when_neutral(tmp_path, db, clock):
    tease = json.dumps({"type": "tease", "desirability": -0.05, "importance": 0.2, "unexpected": 0.2, "boundary": False,
                        "topics": [], "confidence": 0.8})
    provider = FakeProvider([ok(tease)])
    emo = EmotionService(db_path=str(tmp_path / "e.db"), clock=clock, owner_ids={"fake": OWNER}, owner_name="Boss",
                         router=make_router(db, clock, provider), mode="on", appraise_all=True)
    advice = await emo.assess(owner_msg("did you gain weight again"))
    assert "[This looks like a joke or teasing]" in advice.situation
    assert emo.eng.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0  # close to neutral: not an emotional event
    emo.close()
