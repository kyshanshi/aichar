"""Joining in on group talk (the interject permission), and using the name counts as calling."""
import dataclasses
import random
from datetime import timedelta
from pathlib import Path

from aichar.character import SKIP_TOKEN, PromptBuilder, load_persona
from aichar.conversation import ConversationService
from aichar.conversation.advisor import Advice
from aichar.core.config import ConversationConfig
from aichar.emotion import EmotionService
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo

from .conftest import FakeProvider, group_msg, make_router, ok

ROOT = Path(__file__).resolve().parents[1]
PERSONA = load_persona(ROOT / "config" / "persona.example.yaml").model_copy(update={"name": "Finn", "owner_title": "Cap"})
BOTH = {"9001": {"watch": True, "interject": True}}


class Wants:
    """A fake emotion engine: wants to join in or not, as configured."""

    def __init__(self, want=True):
        self.want = want
        self.seen = []
        self.replied = []

    async def assess(self, msg, context=""):
        self.seen.append((msg.text, msg.mentioned_me))
        return Advice(reply=self.want or msg.mentioned_me, situation="[How Finn feels] in a good mood.")

    async def after_reply(self, msg, text):
        self.replied.append(text)


def make(db, clock, transport, provider, advisor, **cfg):
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, **cfg)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": "1001"}), clock=clock, config=conf,
        rng=random.Random(0), advisor=advisor,
    )
    return bus


async def test_interjects_when_he_wants_to_and_prompt_says_nobody_called(db, clock, transport):
    provider = FakeProvider([ok("oh I know this one")])
    adv = Wants(True)
    bus = make(db, clock, transport, provider, adv, groups=BOTH)
    await bus.publish(group_msg("the moon was huge last night", mentioned=False))
    assert [m.text for m in transport.sent] == ["oh I know this one"]
    last = provider.calls[0]["messages"][-1].content
    assert "nobody called you" in last and "[Interject]" in last and SKIP_TOKEN in last
    assert adv.seen == [("the moon was huge last night", False)] and adv.replied == ["oh I know this one"]
    assert [m.role for m in await MessageRepo(db).recent(group_msg("x", mentioned=False).chat, 10)] == ["user", "assistant"]


async def test_no_interject_when_engine_says_no_or_model_declines(db, clock, transport):
    provider = FakeProvider([ok(SKIP_TOKEN)])
    bus = make(db, clock, transport, provider, Wants(False), groups=BOTH)
    await bus.publish(group_msg("so cold today", mentioned=False, msg_id="1"))
    assert provider.calls == [] and transport.sent == []  # the engine does not want to: the model is not even called

    adv = Wants(True)
    bus2 = make(db, clock, transport, provider, adv, groups=BOTH, interject_attempt_cooldown_s=90)
    await bus2.publish(group_msg("it's so cold today", mentioned=False, msg_id="2"))
    assert len(provider.calls) == 1 and transport.sent == []  # the model itself chose to stay silent
    assert adv.replied == []
    # it was considered just now (with a model call): no further call for the next message for a while, so that busy groups do not cost a fortune
    provider.script = [ok("yeah really cold")]
    await bus2.publish(group_msg("freezing", mentioned=False, msg_id="3"))
    assert len(provider.calls) == 1 and transport.sent == []
    # staying silent does not count as interjecting, so there is no long cooldown: after the short interval it may join in again
    clock.advance(seconds=91)
    await bus2.publish(group_msg("seriously cold", mentioned=False, msg_id="4"))
    assert [m.text for m in transport.sent] == ["yeah really cold"]


async def test_cooldown_and_daily_cap(db, clock, transport):
    provider = FakeProvider([ok("mm")])
    bus = make(db, clock, transport, provider, Wants(True), groups=BOTH, interject_cooldown_s=600, interject_max_per_day=2)
    await bus.publish(group_msg("first line", mentioned=False, msg_id="1"))
    # cooldown (someone else speaks: the same person going on would count as an ongoing talk, see test_elsewhere.py)
    await bus.publish(dataclasses.replace(group_msg("second line", mentioned=False, msg_id="2"), sender_id="1003"))
    assert len(transport.sent) == 1
    clock.advance(seconds=601)
    await bus.publish(group_msg("third line", mentioned=False, msg_id="3"))
    assert len(transport.sent) == 2
    clock.advance(seconds=601)
    await bus.publish(group_msg("fourth line", mentioned=False, msg_id="4"))  # used up for today
    assert len(transport.sent) == 2
    # being called is not limited by the interjection rules
    await bus.publish(group_msg("come out", mentioned=True, msg_id="5"))
    assert len(transport.sent) == 3
    clock.advance(days=1)
    await bus.publish(group_msg("a new day", mentioned=False, msg_id="6"))
    assert len(transport.sent) == 4


async def test_watch_only_group_never_interjects(db, clock, transport):
    provider = FakeProvider([ok("should not be said")])
    adv = Wants(True)
    bus = make(db, clock, transport, provider, adv, groups={"9001": {"watch": True}})
    await bus.publish(group_msg("just chatting", mentioned=False))
    assert transport.sent == [] and adv.seen == []


async def test_without_emotion_engine_there_is_no_interjection(db, clock, transport):
    provider = FakeProvider([ok("should not be said")])
    bus = make(db, clock, transport, provider, None, groups=BOTH)
    await bus.publish(group_msg("just chatting", mentioned=False))
    assert transport.sent == [] and provider.calls == []
    assert len(await MessageRepo(db).recent(group_msg("x", mentioned=False).chat, 10)) == 1  # but the message is stored


async def test_broken_engine_means_no_interjection(db, clock, transport):
    class Broken:
        async def assess(self, msg, context=""):
            raise RuntimeError("broken")

        async def after_reply(self, msg, text):
            pass

    provider = FakeProvider([ok("should not be said")])
    bus = make(db, clock, transport, provider, Broken(), groups=BOTH)
    await bus.publish(group_msg("just chatting", mentioned=False))
    assert transport.sent == []  # with a broken engine it still answers when called, but does not join in by itself


async def test_name_in_message_counts_as_being_called(db, clock, transport):
    provider = FakeProvider([ok("what is it")])
    adv = Wants(False)
    bus = make(db, clock, transport, provider, adv, groups={"9001": {"watch": True, "interject": True}})
    await bus.publish(group_msg("Finn you there", mentioned=False, msg_id="1"))
    assert [m.text for m in transport.sent] == ["what is it"]
    assert adv.seen == [("Finn you there", True)]  # for the engine this is being called
    assert "someone is calling you" in provider.calls[0]["messages"][-1].content

    bus2 = make(db, clock, transport, provider, adv, groups={"9001": {"watch": True, "interject": True}},
                name_is_a_call=False)
    await bus2.publish(group_msg("where's Finn", mentioned=False, msg_id="2"))
    assert len(transport.sent) == 1  # with this option off the name does not count


async def test_watch_only_group_needs_a_real_mention(db, clock, transport):
    # a mention of the name does not mean it should speak, even less when someone tells it to be quiet
    provider = FakeProvider([ok("what is it")])
    bus = make(db, clock, transport, provider, Wants(False), groups={"9001": {"watch": True}})
    await bus.publish(group_msg("yes yes this is Finn who wants to sleep", mentioned=False, msg_id="1"))
    assert transport.sent == [] and provider.calls == []
    await bus.publish(group_msg("@Finn are you there", mentioned=True, msg_id="2"))
    assert [m.text for m in transport.sent] == ["what is it"]  # a real mention is answered as usual
    await bus.publish(group_msg("don't talk", mentioned=False, msg_id="3"))
    assert len(transport.sent) == 1  # having just talked does not count as being called either


async def test_name_does_not_matter_in_unwatched_group(db, clock, transport):
    provider = FakeProvider([ok("should not be said")])
    bus = make(db, clock, transport, provider, Wants(True))
    await bus.publish(group_msg("Finn you there", mentioned=False))
    assert transport.sent == []


async def test_real_engine_interjects_depending_on_his_state(tmp_path, db, clock, transport):
    """With the real emotion engine: tired, it ignores small talk from strangers but still answers its owner in the group; in good shape it may join in with strangers too."""
    provider = FakeProvider([ok("yeah I think so too")])
    emo = EmotionService(db_path=str(tmp_path / "e.db"), clock=clock, owner_ids={"fake": "1001"},
                         owner_name="Cap", router=None, mode="on")
    bus = make(db, clock, transport, provider, emo, groups=BOTH, interject_cooldown_s=0, interject_attempt_cooldown_s=0)
    emo.eng.core.energy = 0.3  # low on energy
    await bus.publish(group_msg("nice weather today", mentioned=False, msg_id="1"))  # sender 1002, a stranger
    assert transport.sent == [] and provider.calls == []
    owner_says = dataclasses.replace(group_msg("nice weather today", mentioned=False, msg_id="2"), sender_id="1001")
    await bus.publish(owner_says)
    assert [m.text for m in transport.sent] == ["yeah I think so too"]
    emo.eng.core.energy = 0.9  # full of energy: even joins in on a stranger's small talk
    await bus.publish(group_msg("really nice weather today", mentioned=False, msg_id="3"))
    assert len(transport.sent) == 2
    emo.close()


async def test_observe_mode_never_interjects(tmp_path, db, clock, transport):
    provider = FakeProvider([ok("should not be said")])
    emo = EmotionService(db_path=str(tmp_path / "e.db"), clock=clock, owner_ids={"fake": "1001"},
                         owner_name="Cap", router=None, mode="observe")
    bus = make(db, clock, transport, provider, emo, groups=BOTH)
    await bus.publish(dataclasses.replace(group_msg("nice weather today", mentioned=False), sender_id="1001"))
    assert transport.sent == []
    await bus.publish(group_msg("come out", mentioned=True, msg_id="2"))
    assert len(transport.sent) == 1  # still answers when called
    emo.close()
    _ = timedelta  # keep the import
