"""Owner standing rules: stored in markdown and always included; set or removed in direct chat; group silence is enforced by code; expired rules drop automatically."""
import dataclasses
import json
import random
from datetime import timedelta

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation.rules import OwnerRules, parse
from aichar.core.config import ConversationConfig, RouteConfig
from aichar.core.events import ChatRef
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter
from aichar.storage import LLMCallRepo, MessageRepo, StateRepo

from .conftest import FakeProvider, llm_config, ok, private_msg
from .test_humanlike import PERSONA
from .test_tools import OWNER


def decide(add=(), remove=()):
    return ok(json.dumps({"add": list(add), "remove": list(remove)}, ensure_ascii=False))


def setup(db, clock, transport, tmp_path, replies):
    cfg = llm_config()
    cfg.routes["owner_rules"] = RouteConfig(models=["main"], retries=0)
    provider = FakeProvider(replies)
    router = LLMRouter(config=cfg, providers={"p": provider}, calls=LLMCallRepo(db), clock=clock)
    rules = OwnerRules(path=tmp_path / "rules.md", router=router, clock=clock)
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              groups={"9": {"watch": True, "interject": True}})
    bus = EventBus()
    svc = ConversationService(bus=bus, transport=transport, router=router, messages=MessageRepo(db),
                              prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock,
                              config=conf, rng=random.Random(0), state=StateRepo(db), rules=rules)
    return bus, svc, rules, provider


async def test_owner_sets_and_lifts_group_silence(db, clock, transport, tmp_path):
    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [
        decide(add=[{"text": "Do not talk in groups unless someone mentions you", "kind": "group_silence", "until": ""}]), ok("ok"),
        decide(remove=[1]), ok("sure")])
    await bus.publish(private_msg("don't talk in the group anymore", sender=OWNER, msg_id="1"))
    text = (tmp_path / "rules.md").read_text(encoding="utf-8")
    assert "- Do not talk in groups unless someone mentions you {id=1 kind=group_silence since=" in text
    reply_prompt = provider.calls[1]["messages"][-1].content
    assert "[Standing rules from Cap]" in reply_prompt and "Cap just gave you a new rule" in reply_prompt
    assert rules.group_silenced()
    group = ChatRef("fake", "group", "9")
    named = dataclasses.replace(private_msg("what do you think, Finn", sender="2002", msg_id="2"), chat=group, mentioned_me=False)
    assert svc.mode_for(named) == "listen"  # Mentioning its name does not count: read only, no reply
    at = dataclasses.replace(named, mentioned_me=True)
    assert svc.mode_for(at) == "reply"  # Actual @mention: replies
    await bus.publish(private_msg("you can talk in the group again", sender=OWNER, msg_id="3"))
    assert not rules.group_silenced() and rules.active() == []
    assert svc.mode_for(named) == "reply"  # Restored: mentioning its name counts as addressing it again


async def test_plain_chat_does_not_call_the_judge_and_rules_show_everywhere(db, clock, transport, tmp_path):
    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [ok("haha")])
    (tmp_path / "rules.md").write_text("- Do not mention Cap's server to others\n", encoding="utf-8")  # Written by hand by the owner, no id
    await bus.publish(private_msg("hahaha", sender=OWNER, msg_id="1"))  # Does not look like a rule: skip rule check
    assert len(provider.calls) == 1
    assert "- Do not mention Cap's server to others" in provider.calls[0]["messages"][-1].content
    assert rules.active()[0]["id"] == 1


async def test_rules_expire(db, clock, tmp_path):
    rules = OwnerRules(path=tmp_path / "rules.md", clock=clock)
    until = f"{(clock.now() + timedelta(hours=2)):%Y-%m-%d %H:%M}"
    rules.save([{"text": "don't talk in the group tonight", "id": 1, "kind": "group_silence", "since": "", "until": until}])
    assert rules.group_silenced()
    clock.advance(hours=3)
    assert not rules.group_silenced()
    assert "tonight" not in (tmp_path / "rules.md").read_text(encoding="utf-8")  # Expired rule is removed from the file


async def test_others_cannot_set_rules(db, clock, transport, tmp_path):
    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [ok("why")])
    await bus.publish(private_msg("don't talk in the group anymore", sender="2002", msg_id="1"))
    assert rules.active() == [] and len(provider.calls) == 1  # Only the owner can set standing rules


def test_parse():
    add, remove = parse('{"add": [{"text": "don\'t talk in the group tonight", "kind": "group_silence", "until": "2026-11-18 06:00"},'
                        '{"text": "x", "kind": "bogus", "until": "tomorrow"}], "remove": ["2", "a"]}')
    assert add == [{"text": "don't talk in the group tonight", "kind": "group_silence", "to": "", "until": "2026-11-18 06:00", "quote": ""},
                   {"text": "x", "kind": "", "to": "", "until": "", "quote": ""}] and remove == [2]
    assert parse("no idea") == ([], [])


async def test_reach_rule_is_recorded_with_target_and_expiry(db, clock, transport, tmp_path):
    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [
        decide(add=[{"text": "go cheer up Robin, he has been down lately", "kind": "reach", "to": "account 2002", "until": ""},
                    {"text": "go find somebody", "kind": "reach", "to": "", "until": ""}]), ok("ok")])
    await bus.publish(private_msg("go cheer up Robin", sender=OWNER, msg_id="1"))
    tasks = rules.reach_tasks()
    assert [(t["text"], t["to"]) for t in tasks] == [("go cheer up Robin, he has been down lately", "2002")]  # Does not record when target person is unclear
    assert tasks[0]["until"]  # No deadline given: defaults to 24 hours
    assert "not clear which of the people you know is meant" in provider.calls[1]["messages"][-1].content  # Unmatched entry: tells it to ask the owner who is meant
    rules.complete(tasks[0]["id"])
    assert rules.reach_tasks() == []
    clock.advance(hours=25)
    assert rules.active() == []


async def test_life_runs_reach_task_even_when_score_is_low(tmp_path, db, clock, transport):
    from .test_life_memory import World
    w = World(tmp_path, db, clock, transport, FakeProvider([ok("heard things have been rough lately, I'm here")]), proactive=True)
    rules = OwnerRules(path=tmp_path / "rules.md", clock=clock)
    rules.save([{"text": "go cheer up Robin", "id": 1, "kind": "reach", "to": "2002", "since": "", "until": ""}])
    w.life.bind_rules(rules)
    clock.advance(hours=3)  # Past the half hour right after waking up
    await w.life.tick()
    await w.life._do_reach_tasks()
    assert [m.chat.chat_id for m in transport.sent] == ["2002"]
    assert "go cheer up Robin" in w.provider.calls[-1]["messages"][-1].content
    assert rules.reach_tasks() == []  # Removed once sent
    w.emo.close()


async def test_known_people_lists_every_name_used(db, clock, transport, tmp_path):
    from aichar.storage import MessageRepo as Repo

    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [ok("yeah")])
    await bus.publish(private_msg("you there?", sender="2002", msg_id="1"))  # Called "Robin" in direct chat (see sender_name in conftest)
    names = await Repo(db).names_by_sender()
    assert names.get("2002")
    svc._advisor = type("A", (), {"people": lambda self, p: [("2002", "Robin"), ("3003", "Carl")]})()
    text = await svc._known_people("fake")
    assert "(2002)" in text and "Carl (3003)" in text and "Robin" in text


async def test_unresolved_name_is_retried_with_memory(db, clock, transport, tmp_path):
    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [
        decide(add=[{"text": "go cheer up Sam", "kind": "reach", "to": "", "until": ""}]),
        decide(add=[{"text": "go cheer up Sam", "kind": "reach", "to": "2002", "until": ""}])])
    async def recall():
        return "Sam is Cap's friend, nickname Kiwi (2002)"
    note = await rules.handle("go cheer up Sam", "", "Robin (2002)", recall)
    assert [t["to"] for t in rules.reach_tasks()] == ["2002"] and "gave you a new rule" in note
    assert "Sam is Cap's friend" in provider.calls[1]["messages"][-1].content  # Second check includes memory
    assert len(provider.calls) == 2


def test_prompt_separates_going_to_contact_from_reporting_back():
    from aichar.conversation.rules import PROMPT
    assert "Tell me if you talked to her" in PROMPT and "not even as reach" in PROMPT
    assert "not recorded here" in PROMPT  # contact/tell/mute are handled by reply commands, not recorded during rule checks


async def test_contact_facts_say_nobody_replied(db, clock, transport, tmp_path):
    from datetime import datetime, timezone

    from aichar.storage.repos import StoredMessage as SM

    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [ok("yeah")])
    t = datetime(2026, 11, 18, 12, 58, tzinfo=timezone.utc)

    class Repo:
        async def names_by_sender(self):
            return {"2002": ["Robin", "Sam"]}

        async def recent(self, chat, n):
            return [SM("user", "2002", "Robin", "you there?", t, 1), SM("assistant", "", "", "how have you been lately", t, 2)]

    svc._messages = Repo()
    svc._advisor = type("A", (), {"people": lambda self, p: [("2002", "Robin")]})()
    msg = private_msg("if you talked to Sam, what did she say", sender=OWNER, msg_id="9")
    text = await svc._contact_facts(msg, [])
    assert "how have you been lately" in text and "has not answered since" in text and "do not invent" in text
    assert await svc._contact_facts(private_msg("weather today", sender=OWNER, msg_id="10"), []) == ""


async def test_contact_facts_include_recently_contacted_when_only_pronoun(db, clock, transport, tmp_path):
    from datetime import datetime, timezone

    from aichar.storage.repos import StoredMessage as SM

    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [ok("yeah")])
    t = datetime(2026, 11, 18, 12, 58, tzinfo=timezone.utc)

    class Repo:
        async def names_by_sender(self):
            return {"2002": ["Robin"]}

        async def chats_since(self, platform, since, **kw):
            return [(ChatRef("fake", "private", "2002"), t)]

        async def recent(self, chat, n):
            return [SM("assistant", "", "", "have you eaten yet", t, 1), SM("user", "2002", "Robin", "looking at an art book", t, 2)]

    svc._messages = Repo()
    svc._advisor = type("A", (), {"people": lambda self, p: [("2002", "Robin")]})()
    text = await svc._contact_facts(private_msg("what did you say to her", sender=OWNER, msg_id="9"), [])  # Only says "her/what did you say", without naming her
    assert "have you eaten yet" in text and "looking at an art book" in text


async def test_promise_check_tells_him_not_to_say_going_when_no_task(db, clock, transport, tmp_path):
    bus, svc, rules, provider = setup(db, clock, transport, tmp_path, [ok("yeah")])
    note = svc._promise_check(private_msg("go cheer up Sam", sender=OWNER, msg_id="1"))
    assert "You have no one left to contact" in note and "do not say" in note and "[[tell:" in note
    rules.save([{"text": "go cheer up Robin", "id": 1, "kind": "reach", "to": "2002", "since": "", "until": ""}])
    assert "go cheer up Robin" in svc._promise_check(private_msg("did you talk to her", sender=OWNER, msg_id="2"))
    assert svc._promise_check(private_msg("haha nice weather today", sender=OWNER, msg_id="3")) == ""
