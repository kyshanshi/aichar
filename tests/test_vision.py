"""Looking at pictures: all of them in direct chat, in groups only when the character is addressed; explicit ones are seen but not stored."""
import dataclasses
import random

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation.vision import Vision, parse
from aichar.core.config import ConversationConfig
from aichar.core.events import ChatRef, Segment
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo, StateRepo

from .conftest import FakeProvider, make_router, ok, private_msg
from .test_humanlike import PERSONA
from .test_tools import OWNER


class FakeVision:
    def __init__(self, table):
        self.table, self.asked = table, []

    async def see(self, rid, *, sticker=False):
        self.asked.append(rid)
        return self.table.get(rid)


def make(db, clock, transport, provider, vision):
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              groups={"9": {"watch": True}})
    bus = EventBus()
    ConversationService(bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
                        rng=random.Random(0), state=StateRepo(db), vision=vision)
    return bus


def with_image(msg, rid, text="look"):
    return dataclasses.replace(msg, segments=(Segment("image", {"resource_id": rid, "summary": "[image]"}), Segment.text(text)))


async def last_text(db, chat):
    return (await MessageRepo(db).recent(chat, 5))[0].text


async def test_private_images_are_seen_and_remembered(db, clock, transport):
    vision = FakeVision({"r1": ("a black dog lying on the couch", False)})
    provider = FakeProvider([ok("that dog is so black")])
    bus = make(db, clock, transport, provider, vision)
    msg = with_image(private_msg("x", sender=OWNER), "r1")
    await bus.publish(msg)
    assert "[image: a black dog lying on the couch]look" in provider.calls[0]["messages"][-1].content
    assert "[image: a black dog lying on the couch]" in await last_text(db, msg.chat)  # written back into the chat log


async def test_explicit_images_are_seen_but_not_kept(db, clock, transport):
    vision = FakeVision({"r2": ("a picture better not described", True)})
    provider = FakeProvider([ok("uh why are you sending me this")])
    bus = make(db, clock, transport, provider, vision)
    msg = with_image(private_msg("x", sender=OWNER), "r2")
    await bus.publish(msg)
    assert "[image: a picture better not described]" in provider.calls[0]["messages"][-1].content  # visible for this turn
    assert (await last_text(db, msg.chat)).startswith("[image]")  # not in the log


async def test_group_images_only_when_talking_to_him(db, clock, transport):
    vision = FakeVision({"g1": ("a picture of a cat", False), "g2": ("a picture of a dog", False)})
    provider = FakeProvider([ok("haha")])
    bus = make(db, clock, transport, provider, vision)
    group = ChatRef("fake", "group", "9")
    plain = dataclasses.replace(with_image(private_msg("x", sender="2002", msg_id="1"), "g1"), chat=group, mentioned_me=False)
    await bus.publish(plain)  # a picture somebody drops into the group: not looked at
    assert vision.asked == []
    called = dataclasses.replace(with_image(private_msg("x", sender="2002", msg_id="2"), "g2", "@Finn look"),
                                 chat=group, mentioned_me=True)
    await bus.publish(called)  # mentioned: looked at
    assert vision.asked == ["g2"]


def test_parse_and_cache():
    assert parse('{"desc": "a cat", "nsfw": false}') == ("a cat", False)
    assert parse('sure {"desc": "", "nsfw": true}') is None
    assert parse("a cat asleep") == ("a cat asleep", False)


async def test_vision_caches_and_survives_missing_images(db, clock):
    from .conftest import llm_config
    from aichar.core.config import RouteConfig
    from aichar.llm_router import LLMRouter
    from aichar.storage import LLMCallRepo
    cfg = llm_config()
    cfg.routes["image_describe"] = RouteConfig(models=["main"], retries=0)
    provider = FakeProvider([ok('{"desc": "a cat", "nsfw": false}')])
    fetched = []

    async def fetch(rid):
        fetched.append(rid)
        return (b"\x89PNG", "image/png") if rid == "ok" else None

    v = Vision(router=LLMRouter(config=cfg, providers={"p": provider}, calls=LLMCallRepo(db), clock=clock), fetch=fetch)
    assert await v.see("ok") == ("a cat", False)
    assert await v.see("ok") == ("a cat", False) and fetched == ["ok"]  # the second time it is neither fetched nor described again
    content = provider.calls[0]["messages"][0].content
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert await v.see("missing") is None  # pictures that cannot be fetched, such as store stickers: not looked at
