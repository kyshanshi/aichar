"""Messages sent unprompted (writing first, good morning, good night) are reviewed too; if little or nothing is left, nothing is sent; with the switch off they are not reviewed."""
import random

import pytest

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation import review as rv
from aichar.core.config import ConversationConfig, RouteConfig
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter
from aichar.storage import LLMCallRepo, MessageRepo, StateRepo

from .conftest import llm_config, private_msg
from .test_humanlike import PERSONA
from .test_review import RULES, Brain


@pytest.fixture(autouse=True)
def _skip_repeat_check(monkeypatch):
    monkeypatch.setattr(rv, "drop_unproven", lambda problems, earlier, own_recent=None: (problems, []))


def make(db, clock, transport, tmp_path, brain, **kw):
    rules = tmp_path / "rules.md"
    rules.write_text(RULES, encoding="utf-8")
    cfg = llm_config()
    cfg.routes["reply_review"] = RouteConfig(models=["main"], retries=0)
    router = LLMRouter(config=cfg, providers={"p": brain}, calls=LLMCallRepo(db), clock=clock)
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              style_filter=True, review=True, review_rules_file=str(rules), **kw)
    return ConversationService(bus=EventBus(), transport=transport, router=router, messages=MessageRepo(db),
                               prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {}), clock=clock, config=conf,
                               rng=random.Random(0), state=StateRepo(db))


CHAT = private_msg("x").chat
DRAFT = "did you practise guitar today, don't let work make you forget it"


async def test_proactive_is_reviewed_and_dropped_when_emptied(db, clock, transport, tmp_path):
    brain = Brain(DRAFT, {"ok": False, "problems": [{"rule": 2, "where": DRAFT, "fix": "delete"}]})
    svc = make(db, clock, transport, tmp_path, brain)
    assert await svc.speak(CHAT, "Cap", "feel like saying something to Cap") is False
    assert transport.sent == []
    assert brain.review_prompts and "Finn writing to Cap first" in brain.review_prompts[0]


async def test_proactive_partial_delete_keeps_the_rest(db, clock, transport, tmp_path):
    brain = Brain("just saw a funny video of penguins walking like people\ndon't just study all day", {"ok": False, "problems": [{"rule": 6, "where": "don't just study all day", "fix": "delete"}]})
    svc = make(db, clock, transport, tmp_path, brain)
    assert await svc.speak(CHAT, "Cap", "feel like saying something to Cap") is True
    assert "don't just study all day" not in "\n".join(m.text for m in transport.sent)


async def test_proactive_review_switch_off_is_old_behaviour(db, clock, transport, tmp_path):
    brain = Brain(DRAFT, {"ok": False, "problems": [{"rule": 2, "where": DRAFT, "fix": "delete"}]})
    svc = make(db, clock, transport, tmp_path, brain, review_proactive=False)
    assert await svc.speak(CHAT, "Cap", "feel like saying something to Cap") is True
    assert brain.review_prompts == []
