"""Plans have an end time; "did you check" always means looking again; contradictions are caught before sending."""
import json
import random
from datetime import timedelta

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation.consistency import VERIFY
from aichar.core.config import ConversationConfig
from aichar.event_bus import EventBus
from aichar.life import DayPlanner
from aichar.storage import MessageRepo

from .conftest import FakeProvider, make_router, ok, private_msg
from .test_humanlike import PERSONA
from .test_life_memory import make_planner
from .test_tools import OWNER, FakeMcp, make_tools, pick
from .test_web import client as web_client
from aichar.web.service import WebService

PLAN = json.dumps([{"t": "15:30", "end": "16:00", "do": "took the books back to the library"},
                   {"t": "17:05", "do": "browsed the thrift store"},
                   {"t": "18:20", "end": "19:00", "do": "walked by the river and bought groceries"}], ensure_ascii=False)


# ------------------------------------------------------------------ "did you check"
def test_what_counts_as_asking_whether_he_checked():
    for s in ("did you check", "did you really check", "have you even looked", "did you actually look it up", "check it again", "did you google it"):
        assert VERIFY.search(s), s
    for s in ("go ahead and check", "lovely weather today", "what are you doing"):
        assert not VERIFY.search(s), s


def make(db, clock, transport, provider, **kw):
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              consistency_check=kw.pop("check", False))
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}, can_browse="web" in kw), clock=clock,
        config=conf, rng=random.Random(0), **kw)
    return bus


async def test_asking_if_he_checked_always_rechecks_the_server(db, clock, transport):
    fake = FakeMcp()
    provider = FakeProvider([ok("had a look"), pick(("server.load_average", {})), pick(), ok("checked the server again, load 0.12")])
    tools = make_tools(db, clock, provider, fake)
    bus = make(db, clock, transport, provider, tools=tools)
    await bus.publish(private_msg("have a look for me", sender=OWNER, msg_id="1"))  # no keyword, so no lookup
    assert fake.calls == []
    await MessageRepo(db).add(private_msg("x", sender=OWNER).chat, role="user", sender_id=OWNER, sender_name="",
                              text="how's the server load", segments=(), platform_msg_id="h", created_at=clock.utcnow())
    await bus.publish(private_msg("did you really check", sender=OWNER, msg_id="2"))
    assert fake.calls == [("load_average", {})] and transport.sent[-1].text == "checked the server again, load 0.12"


async def test_asking_if_he_checked_makes_him_search_again(db, clock, transport):
    provider = FakeProvider([ok("[[search: Lisbon weather]]"), ok("searched it again, cloudy, 9 degrees at most")])
    web = WebService(router=None, persona_name="Finn", client=web_client([]))
    bus = make(db, clock, transport, provider, web=web)
    await bus.publish(private_msg("did you check? don't lie to me", sender="3003"))
    assert "[Must check again]" in provider.calls[0]["messages"][-1].content
    assert transport.sent[-1].text == "searched it again, cloudy, 9 degrees at most"


async def test_plain_replies_are_not_checked(db, clock, transport):
    provider = FakeProvider([ok("haha")])
    bus = make(db, clock, transport, provider, check=True)
    await bus.publish(private_msg("lol dead", sender=OWNER))
    assert len(provider.calls) == 1


# ------------------------------------------------------------------ whereabouts: too long in one place
def _own(mins, text):
    from datetime import datetime, timezone
    from aichar.storage.repos import StoredMessage
    t0 = datetime(2026, 11, 16, 16, 6, tzinfo=timezone.utc)
    return StoredMessage("assistant", "self", "Finn", text, t0 + timedelta(minutes=mins), 1)


def test_whereabouts_warns_after_an_hour_in_one_place():
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from aichar.conversation.consistency import whereabouts
    now = datetime(2026, 11, 16, 16, 6, tzinfo=timezone.utc).astimezone(ZoneInfo("UTC"))
    own = [_own(0, "I'm at the library returning books, going to look around the thrift store next"), _own(1, "ok I'm at the thrift store"), _own(61, "still at the thrift store digging around")]
    text = whereabouts(own, now + timedelta(minutes=108))
    assert text.startswith("[Where you said you were] At 16:07 you said you were at the thrift store. That was 1 h 47 min ago") and "do not say you are still at the thrift store" in text
    assert whereabouts(own, now + timedelta(minutes=40)) == ""  # less than an hour
    assert whereabouts(own + [_own(100, "done with the radios, leaving now, heading to the river")], now + timedelta(minutes=108)) == ""  # said it left
    assert whereabouts([_own(0, "I'm at home lying down")], now + timedelta(hours=3)) == ""  # being at home for long is normal


async def test_a_fix_that_changes_nothing_is_ignored(db, clock, transport):
    provider = FakeProvider([ok("I just got home"), ok('{"ok": false, "problem": "x", "fixed": "I just got home."}')])
    bus = make(db, clock, transport, provider, check=True)
    await bus.publish(private_msg("where are you", sender=OWNER))
    assert [m.text for m in transport.sent] == ["I just got home"]


# ------------------------------------------------------------------ do not dig in when doubted
def test_what_counts_as_a_challenge():
    from aichar.conversation.consistency import CHALLENGE
    for s in ("are you sure", "that's not right", "I think you're wrong", "for real?", "bullshit", "did you make that up", "how do you know"):
        assert CHALLENGE.search(s), s
    for s in ("where are you", "have you eaten", "ok"):
        assert not CHALLENGE.search(s), s


async def test_not_challenged_no_note(db, clock, transport):
    from aichar.conversation.consistency import CHALLENGE_NOTE
    provider = FakeProvider([ok("haha")])
    bus = make(db, clock, transport, provider, check=True)
    await bus.publish(private_msg("lol dead", sender=OWNER))
    assert all(CHALLENGE_NOTE not in m.content for m in provider.calls[0]["messages"])
