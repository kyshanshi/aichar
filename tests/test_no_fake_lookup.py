"""Saying "I checked", "I looked again" or "it says online" without a lookup is stopped by code."""
import random

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation.style import lookup_claim
from aichar.core.config import ConversationConfig
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo
from aichar.web.service import WebService

from .conftest import FakeProvider, make_router, ok, private_msg
from .test_humanlike import PERSONA
from .test_tools import OWNER, FakeMcp, make_tools, pick
from .test_web import client as web_client


def test_what_counts_as_claiming_a_lookup():
    for s in ("just looked it up again, only those few are connected", "I checked online, it's about like this", "it says online it'll rain today", "yep, just checked the server for you again", "googled it, it's all calendars"):
        assert lookup_claim(s), s
    for s in ("I can only look up the city", "can't find it", "I haven't looked this up", "the ones I looked up last time", "there were three when I checked the site before", "I watched a movie", "have a look", "don't look it up"):
        assert not lookup_claim(s), s


def make(db, clock, transport, provider, **kw):
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}, can_browse="web" in kw), clock=clock,
        config=conf, rng=random.Random(0), **kw)
    return bus


async def test_claim_without_lookup_is_rewritten(db, clock, transport):
    provider = FakeProvider([ok("just checked the forecast, rain tomorrow"), ok("haven't looked, no idea")])
    bus = make(db, clock, transport, provider)
    await bus.publish(private_msg("will it rain tomorrow", sender="3003"))
    assert [m.text for m in transport.sent] == ["haven't looked, no idea"]
    note = provider.calls[1]["messages"][-1].content
    assert "[Rewrite]" in note and "you did not look anything up" in note


async def test_if_he_still_claims_those_lines_are_dropped(db, clock, transport):
    provider = FakeProvider([ok("just checked the forecast, rain tomorrow"), ok("it says online it'll rain tomorrow\ntake an umbrella")])
    bus = make(db, clock, transport, provider)
    await bus.publish(private_msg("will it rain tomorrow", sender="3003"))
    assert [m.text for m in transport.sent] == ["take an umbrella"]


async def test_owner_server_question_gets_a_real_lookup_instead(db, clock, transport):
    fake = FakeMcp()
    provider = FakeProvider([pick(), ok("just checked the server again, only three"), pick(("server.load_average", {})), pick(),
                             ok("checked the server, load is only 0.12")])
    tools = make_tools(db, clock, provider, fake)
    bus = make(db, clock, transport, provider, tools=tools)
    await bus.publish(private_msg("how's the server doing", sender=OWNER))
    assert fake.calls == [("load_average", {})]  # the first pass says no tool is needed, but the reply claims a look: so it really looks
    assert [m.text for m in transport.sent] == ["checked the server, load is only 0.12"]
    assert "[You just checked Cap's server]" in provider.calls[-1]["messages"][-1].content


async def test_real_lookup_is_not_blocked(db, clock, transport):
    provider = FakeProvider([ok("[[search: Lisbon weather]]"), ok("it says online it's cloudy today, 9 degrees at most")])
    web = WebService(router=None, persona_name="Finn", client=web_client([]))
    bus = make(db, clock, transport, provider, web=web)
    await bus.publish(private_msg("is it cold in Lisbon today", sender="3003"))
    assert [m.text for m in transport.sent] == ["it says online it's cloudy today, 9 degrees at most"] and len(provider.calls) == 2
