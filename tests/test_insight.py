"""Think first: before replying, the chat is analysed once from the outside, and the result goes into [Current situation]."""
import random

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation.insight import NOTE_HEAD, TASK_INSIGHT
from aichar.core.config import ConversationConfig, RouteConfig
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter
from aichar.llm_router.provider import LLMError, LLMResult
from aichar.storage import LLMCallRepo, MessageRepo, StateRepo

from .conftest import llm_config, private_msg
from .test_humanlike import PERSONA
from .test_tools import OWNER


class Brain:
    def __init__(self, fail_insight=False):
        self.calls: list[str] = []
        self.fail_insight = fail_insight

    async def complete(self, *, model, messages, max_tokens, temperature, timeout_s) -> LLMResult:
        last = messages[-1].content if isinstance(messages[-1].content, str) else ""
        self.calls.append(last)
        if "You are an analyst watching from the side" in last:
            if self.fail_insight:
                raise LLMError("down", retryable=False)
            return LLMResult("1. Sarcastic, disappointed 2. Finn promised a reminder and forgot 3. Admit it straight away and make up for it, do not say it was not on purpose", 10, 5)
        return LLMResult("that's on me, sorry", 10, 5)


def setup(db, clock, transport, brain, insight=True, route=True):
    cfg = llm_config()
    if route:
        cfg.routes[TASK_INSIGHT] = RouteConfig(models=["main"], retries=0)
    router = LLMRouter(config=cfg, providers={"p": brain}, calls=LLMCallRepo(db), clock=clock)
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              insight=insight)
    bus = EventBus()
    ConversationService(bus=bus, transport=transport, router=router, messages=MessageRepo(db),
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock,
                        config=conf, rng=random.Random(0), state=StateRepo(db))
    return bus


async def test_reply_sees_the_analysis(db, clock, transport):
    brain = Brain()
    bus = setup(db, clock, transport, brain)
    await bus.publish(private_msg("wow, so much for keeping your word", sender="2002", msg_id="1"))
    ask = next(c for c in brain.calls if "You are an analyst watching from the side" in c)
    assert "wow, so much for keeping your word" in ask and "Do not write lines for Finn" in ask
    reply_prompt = brain.calls[-1]
    assert NOTE_HEAD in reply_prompt and "Admit it straight away and make up for it" in reply_prompt
    assert [m.text for m in transport.sent] == ["that's on me, sorry"]


async def test_off_or_no_route_means_no_extra_call(db, clock, transport):
    for kw in ({"insight": False}, {"route": False}):
        brain = Brain()
        bus = setup(db, clock, transport, brain, **kw)
        await bus.publish(private_msg("you there?", sender="2002", msg_id=f"x{len(kw)}{list(kw)[0]}"))
        assert not any("You are an analyst watching from the side" in c for c in brain.calls) and NOTE_HEAD not in brain.calls[-1]


async def test_failed_analysis_still_replies(db, clock, transport):
    brain = Brain(fail_insight=True)
    bus = setup(db, clock, transport, brain)
    await bus.publish(private_msg("you there?", sender="2002", msg_id="1"))
    assert [m.text for m in transport.sent] == ["that's on me, sorry"] and NOTE_HEAD not in brain.calls[-1]


async def test_not_done_only_when_accused(db, clock, transport):
    """Even if the analysis marks [[not done: x]], it only counts when they accuse the character ("I just don't drink coffee" accuses nobody)."""
    from aichar.conversation.common import NOT_DONE_HEAD

    class B(Brain):
        async def complete(self, *, model, messages, max_tokens, temperature, timeout_s):
            last = messages[-1].content if isinstance(messages[-1].content, str) else ""
            if "You are an analyst watching from the side" in last:
                self.calls.append(last)
                return LLMResult("1. Talking about themselves 2. none 3. Pick it up\n[[not done: eating breakfast]]", 10, 5)
            return await super().complete(model=model, messages=messages, max_tokens=max_tokens,
                                          temperature=temperature, timeout_s=timeout_s)

    brain = B()
    bus = setup(db, clock, transport, brain)
    await bus.publish(private_msg("I just don't drink coffee, that's all", sender="2002", msg_id="1"))
    assert NOT_DONE_HEAD not in brain.calls[-1]
    await bus.publish(private_msg("did you drink my coke again", sender="2002", msg_id="2"))
    assert NOT_DONE_HEAD in brain.calls[-1] or any(NOT_DONE_HEAD in c for c in brain.calls[-3:])
