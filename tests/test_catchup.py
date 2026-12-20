"""Messages that were never answered: the character first decides whether to reply; if the model is down they stay open for the next try; strangers are left alone."""
import random
from datetime import timedelta

from aichar.character import SKIP_TOKEN, PromptBuilder
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig
from aichar.event_bus import EventBus
from aichar.llm_router.provider import LLMError
from aichar.storage import MessageRepo, StateRepo

from .conftest import FakeProvider, make_router, ok, private_msg
from .test_humanlike import PERSONA
from .test_tools import OWNER


def make(db, clock, transport, provider):
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    return ConversationService(bus=EventBus(), transport=transport, router=make_router(db, clock, provider, retries=0),
                               messages=MessageRepo(db), prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}),
                               clock=clock, config=conf, rng=random.Random(0), state=StateRepo(db))


async def seed(db, clock, chat, *, replied_before=True, minutes_ago=30):
    repo = MessageRepo(db)
    t = clock.utcnow() - timedelta(minutes=minutes_ago)
    if replied_before:
        await repo.add(chat, role="assistant", sender_id="self", sender_name="Finn", text="good night", segments=(),
                       platform_msg_id="", created_at=t - timedelta(hours=9))
    for k, text in enumerate(["morning", "are you up yet"]):
        await repo.add(chat, role="user", sender_id=chat.chat_id, sender_name="Cap", text=text, segments=(),
                       platform_msg_id=f"m{k}", created_at=t + timedelta(seconds=k))


async def test_unanswered_messages_are_judged_and_answered(db, clock, transport):
    chat = private_msg("x", sender=OWNER).chat
    await seed(db, clock, chat)
    provider = FakeProvider([ok("just woke up, morning")])
    svc = make(db, clock, transport, provider)
    assert await svc.catch_up() == 1
    assert [m.text for m in transport.sent] == ["just woke up, morning"]
    last = provider.calls[0]["messages"][-1].content
    assert "morning\nare you up yet" in last and "30 minutes ago" in last and "First decide whether to reply at all" in last
    assert await svc.catch_up() == 0 and len(provider.calls) == 1  # already dealt with, not looked at again


async def test_he_may_decide_not_to_reply(db, clock, transport):
    chat = private_msg("x", sender=OWNER).chat
    await seed(db, clock, chat, minutes_ago=600)
    provider = FakeProvider([ok(SKIP_TOKEN)])
    svc = make(db, clock, transport, provider)
    assert await svc.catch_up() == 0 and transport.sent == []
    assert await svc.catch_up() == 0 and len(provider.calls) == 1  # decided not to reply: that counts as dealt with


async def test_model_down_means_try_again_later(db, clock, transport):
    chat = private_msg("x", sender=OWNER).chat
    await seed(db, clock, chat)
    provider = FakeProvider([LLMError("network error: ConnectError", retryable=True), ok("just saw this")])
    svc = make(db, clock, transport, provider)
    assert await svc.catch_up() == 0 and transport.sent == []  # model not reached: not dealt with
    assert await svc.catch_up() == 1 and [m.text for m in transport.sent] == ["just saw this"]


async def test_strangers_too_old_and_fresh_messages_are_left_alone(db, clock, transport):
    provider = FakeProvider([ok("should never be called")])
    svc = make(db, clock, transport, provider)
    await seed(db, clock, private_msg("x", sender="5005").chat, replied_before=False)  # someone it never answered before
    await seed(db, clock, private_msg("x", sender="6006").chat, minutes_ago=15 * 60)  # older than 14 hours
    await seed(db, clock, private_msg("x", sender="7007").chat, minutes_ago=1)  # just arrived: the normal pipeline is on it
    assert await svc.catch_up() == 0 and provider.calls == []


async def test_catch_up_also_checks_whether_they_asked_him_to_draw(db, clock, transport):
    """Someone asks for a drawing while the character is offline: catching up must check for work requests too, or it only promises with words."""
    from .test_work import StubWork
    chat = private_msg("x", sender="2001").chat
    await seed(db, clock, chat)
    provider, work = FakeProvider([ok("ok I'll get on it")]), StubWork()
    svc = make(db, clock, transport, provider)
    svc._work = work
    assert await svc.catch_up() == 1
    assert work.considered == 1 and "[Work] You agreed" in provider.calls[0]["messages"][-1].content


async def test_queued_lines_are_said_once(db, clock, transport):
    """Lines queued by the owner are said once after connecting, following the instruction, and then cleared."""
    chat = private_msg("x", sender=OWNER).chat
    await seed(db, clock, chat)
    provider = FakeProvider([ok("shouldn't have taken that back, I really was tired. talk to you tomorrow")])
    svc = make(db, clock, transport, provider)
    state = StateRepo(db)
    await state.set("conversation.say_queue", [{"chat": chat.key, "who": "your Cap", "instruction": "say what was left unsaid after taking the message back"}],
                    clock.now())
    assert await svc.say_queued() == 1
    assert [m.text for m in transport.sent] == ["shouldn't have taken that back, I really was tired. talk to you tomorrow"]
    assert "say what was left unsaid after taking the message back" in provider.calls[0]["messages"][-1].content
    assert await state.get("conversation.say_queue") == [] and await svc.say_queued() == 0


async def test_no_model_calls_while_transport_offline(db, clock, transport):
    """While the transport is down, catching up calls no model, since nothing could be sent; it resumes once connected."""
    chat = private_msg("x", sender=OWNER).chat
    await seed(db, clock, chat)
    provider = FakeProvider([ok("just woke up, morning")])
    svc = make(db, clock, transport, provider)
    svc.transport_online = False
    assert await svc.catch_up() == 0 and provider.calls == [] and transport.sent == []
    svc.transport_online = True
    assert await svc.catch_up() == 1 and [m.text for m in transport.sent] == ["just woke up, morning"]
