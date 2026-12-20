"""More like a real person: example lines, reply timing, filters for assistant-speak and repeated patterns.
Fake clock, fake model, temporary database; nothing is really sent."""
import random
from pathlib import Path

from aichar.character import PromptBuilder, load_persona
from aichar.conversation import ConversationService
from aichar.conversation.style import polish
from aichar.core.config import ConversationConfig
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo, StateRepo

from .conftest import FakeProvider, make_router, ok, private_msg

ROOT = Path(__file__).resolve().parents[1]
PERSONA = load_persona(ROOT / "config" / "persona.example.yaml").model_copy(update={"name": "Finn", "owner_title": "Cap"})


def make(db, clock, transport, provider, **cfg):
    bus = EventBus()
    base = dict(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    base.update(cfg)
    conf = ConversationConfig(**base)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": "1001"}), clock=clock, config=conf,
        rng=random.Random(0), state=StateRepo(db),
    )
    return bus


def msg(clock, text, n):
    return private_msg(text, msg_id=str(n), at=clock.utcnow())


def test_polish_makes_it_look_typed_by_hand():
    assert polish("fine.") == "fine"
    assert polish("1. this first\n2. then that.\n**good** one😀") == "this first\nthen that\ngood one😀"  # an emoji now and then is fine
    # removing emoji must not cut a sentence in half; only those after the third go, and kaomoji are still removed
    assert polish("I love you too?\nhere's one back 🐱🤝🐶") == "I love you too?\nhere's one back 🐱🤝🐶"
    assert polish("yay😀😀😀😀😀") == "yay😀😀😀"
    assert polish("fine(*^^*)") == "fine"
    assert polish("here you go\n```py\nfor i in a:\n    print(i)\n```") == "here you go\nfor i in a:\n    print(i)"  # code is kept, only the ``` markers go
    assert polish("wait...") == "wait..." and polish("```\n```") == ""


def test_persona_examples_and_refusal_rule_reach_the_prompt():
    persona = PERSONA.model_copy(update={"example_lines": ["asked something it does not know: no idea honestly"]})
    text = PromptBuilder(persona).system_prompt()
    assert "do not copy these lines" in text and "asked something it does not know: no idea honestly" in text
    assert "take it seriously if you can answer" in text and "half a sentence, one word" in text
    assert "nobody's assistant" not in text and "can't be bothered" not in text  # the old "refuse when lazy" rule was dropped
    real = load_persona(ROOT / "config" / "persona.example.yaml")
    assert real.example_lines  # the example persona has example lines too


async def test_normal_reply_costs_one_call_and_filter_is_off_by_default(db, clock, transport):
    provider = FakeProvider([ok("here.")])
    bus = make(db, clock, transport, provider, style_filter=True)
    await bus.publish(msg(clock, "you there?", 1))
    assert [m.text for m in transport.sent] == ["here"] and len(provider.calls) == 1
    off = FakeProvider([ok("1. good\n2. ok")])
    bus2 = make(db, clock, transport, off)
    await bus2.publish(msg(clock, "how is it", 2))
    assert len(off.calls) == 1 and [m.text for m in transport.sent[-2:]] == ["1. good", "2. ok"]  # filter off: sent line by line as it is


async def test_rewrite_that_is_worse_or_fails_keeps_the_original(db, clock, transport):
    provider = FakeProvider([ok("I hope this helps"), ok("As an AI assistant, here is the list:\n1. A\n2. B")])
    bus = make(db, clock, transport, provider, style_filter=True)
    await bus.publish(msg(clock, "did you fix it", 1))
    assert [m.text for m in transport.sent] == ["I hope this helps"]


async def test_long_message_takes_longer_to_read(db, clock, transport):
    bus = make(db, clock, transport, FakeProvider([ok("mm")]), read_chars_per_s=10, read_delay_max_s=4)
    await bus.publish(msg(clock, "x" * 30, 1))
    assert 3.0 in clock.slept
    clock.slept.clear()
    await bus.publish(msg(clock, "x" * 400, 2))
    assert 4.0 in clock.slept and max(clock.slept) <= 4.0  # there is an upper limit


async def test_first_message_after_a_gap_may_be_seen_late_but_not_mid_chat_or_urgent(db, clock, transport):
    provider = FakeProvider([ok("just saw this"), ok("yeah yeah"), ok("what happened")])
    bus = make(db, clock, transport, provider, slow_start_chance=1.0, slow_start_min_s=60, slow_start_max_s=60)
    t0 = clock.utcnow()
    await bus.publish(msg(clock, "what are you doing", 1))
    assert (clock.utcnow() - t0).total_seconds() >= 60  # the first message after a gap: answered after a while
    assert "You only saw these messages after a while" in provider.calls[0]["messages"][-1].content
    t1 = clock.utcnow()
    await bus.publish(msg(clock, "and you?", 2))  # in the middle of a chat: seen at once
    assert (clock.utcnow() - t1).total_seconds() < 5
    assert "You only saw these messages after a while" not in provider.calls[1]["messages"][-1].content
    clock.advance(hours=1)
    t2 = clock.utcnow()
    await bus.publish(msg(clock, "it's urgent, answer me", 3))  # urgent messages do not wait
    assert (clock.utcnow() - t2).total_seconds() < 5 and len(transport.sent) == 3


# ------------------------------------------------------------------ replying too much, saying the same in other words
async def test_plain_ok_after_his_statement_needs_no_reply(db, clock, transport):
    provider = FakeProvider([ok("going to cook now")])
    bus = make(db, clock, transport, provider)
    await bus.publish(msg(clock, "what are you up to?", 1))
    for n, t in enumerate(("okok", "alright", "go ahead~"), start=2):
        await bus.publish(msg(clock, t, n))
    assert [m.text for m in transport.sent] == ["going to cook now"] and len(provider.calls) == 1


# ------------------------------------------------------------------ asked about the other person: do not answer with its own life
def test_question_about_the_asker_is_flagged(clock):
    from aichar.character.prompt import asks_about_self
    for t in ("what did I have for dinner yesterday?", "do I usually eat breakfast?", "so what am I having for dinner today?", "when is my class, eight or ten?", "do you remember where I live?"):
        assert asks_about_self(t), t
    for t in ("I'm hungry", "I'm eating, talk later", "what did we say we'd do this weekend?", "I'll skip dinner after all", "what are you up to?"):
        assert not asks_about_self(t), t
    b = PromptBuilder(PERSONA, owner_ids={"fake": "1001"})
    text = b.situation(inbound=private_msg("what did I have for dinner yesterday?", sender="1001", at=clock.utcnow()), now=clock.now())
    assert "[They are asking about themselves] “I” in this message is Cap" in text and "Do not answer with your own life" in text
    assert "[They are asking" not in b.situation(inbound=private_msg("I'm hungry", sender="1001", at=clock.utcnow()), now=clock.now())

