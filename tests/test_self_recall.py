"""The character takes back its own messages.
Within two minutes after sending, the prompt says it can take the last message back; if the reply starts with [[recall]], code deletes that message and the log shows that one was deleted."""
import json
import random

import pytest

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter
from aichar.llm_router.provider import LLMResult
from aichar.storage import LLMCallRepo, MessageRepo, StateRepo

from .conftest import FakeTransport, llm_config, private_msg
from .test_humanlike import PERSONA


class RecallTransport(FakeTransport):
    """A fake platform that numbers messages and can delete them."""

    def __init__(self) -> None:
        super().__init__()
        self.recalled: list[int] = []

    async def send(self, message):
        await super().send(message)
        return 100 + len(self.sent)

    async def recall(self, chat, message_seq: int) -> bool:
        self.recalled.append(message_seq)
        return True


class Brain:
    def __init__(self, replies: list[str]) -> None:
        self.replies, self.prompts = list(replies), []

    async def complete(self, *, model, messages, max_tokens, temperature, timeout_s) -> LLMResult:
        self.prompts.append(messages[-1].content if isinstance(messages[-1].content, str) else "")
        return LLMResult(self.replies.pop(0), 10, 5)

    async def aclose(self):
        pass


def setup(db, clock, transport, brain, mode="log", log_file="", want_svc=False):
    router = LLMRouter(config=llm_config(), providers={"p": brain}, calls=LLMCallRepo(db), clock=clock)
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              self_recall=mode, recall_log=log_file if log_file != "x" else "")
    bus = EventBus()
    messages = MessageRepo(db)
    svc = ConversationService(bus=bus, transport=transport, router=router, messages=messages,
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {}), clock=clock, config=conf,
                        rng=random.Random(0), state=StateRepo(db))
    return (bus, messages, svc) if want_svc else (bus, messages)


@pytest.mark.parametrize("mode", ["log", "on"])
async def test_seen_message_is_never_taken_back(db, clock, tmp_path, mode):
    """A message that was seen (answered after it was sent) may not be taken back; while the feature is off, every wish to do so is logged."""
    t = RecallTransport()
    f = tmp_path / "r.jsonl"
    brain = Brain(["the exam is on Wednesday", "[[recall]]wrong, it's on Thursday"])
    bus, messages = setup(db, clock, t, brain, mode, str(f))
    await bus.publish(private_msg("what day is the exam", msg_id="1"))
    await bus.publish(private_msg("you sure?", msg_id="2"))
    assert "[You can take it back]" not in brain.prompts[1]
    assert t.recalled == []
    assert [m.text for m in t.sent] == ["the exam is on Wednesday", "wrong, it's on Thursday"]  # the [[recall]] marker itself is never sent
    texts = [m.text for m in await messages.recent(private_msg("x").chat, 10)]
    assert "the exam is on Wednesday" in texts
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["text"] == "the exam is on Wednesday" and "already seen" in rows[0]["verdict"] and rows[0]["incoming"] == "you sure?"


@pytest.mark.parametrize("mode,done", [("log", []), ("off", []), ("on", [101])])
async def test_unseen_message_only_in_on_mode(db, clock, mode, done):
    t = RecallTransport()
    bus, messages, svc = setup(db, clock, t, Brain(["the exam is on Wednesday"]), mode, want_svc=True)
    await bus.publish(private_msg("what day is the exam", msg_id="1"))
    svc._last_in[private_msg("x").chat.key] -= 1  # the fake clock sends and receives at the same moment: move their message one second earlier
    clock.advance(5)
    assert await svc._recall_which(private_msg("x").chat, "the exam is on") is bool(done)
    assert t.recalled == done


async def test_message_that_arrives_while_he_is_still_sending_counts_as_seen(db, clock):
    t = RecallTransport()
    bus, messages, svc = setup(db, clock, t, Brain(["the exam is on Wednesday"]), "on", want_svc=True)
    await bus.publish(private_msg("what day is the exam", msg_id="1"))
    chat = private_msg("x").chat
    svc._mine_recent[chat.key][-1]["at"] += 5  # sent in several messages, logged only after the last one
    svc._last_in[chat.key] += 2
    svc._mine_recent[chat.key][-1]["since"] = svc._last_in[chat.key] - 1
    assert not await svc._recall_which(chat, "the exam is on") and t.recalled == []


async def test_recall_without_a_correction_is_not_done_and_he_replies_instead(db, clock):
    """Only [[recall: ...]] and no correction: nothing is deleted, it answers normally instead."""
    t = RecallTransport()
    brain = Brain(["mm so tired, off to sleep", "[[recall: mm so tired, off to sleep]]", "[[recall]]I really was tired, talk to you tomorrow"])
    bus, messages = setup(db, clock, t, brain)
    await bus.publish(private_msg("this early?", msg_id="1"))
    await bus.publish(private_msg("you write me this late and then just go to sleep?", msg_id="2"))
    assert "You only took a message back" in brain.prompts[2]
    assert t.recalled == []  # deleting without a word is not done; neither is the marker in the rewrite
    assert [m.text for m in t.sent] == ["mm so tired, off to sleep", "I really was tired, talk to you tomorrow"]
    texts = [m.text for m in await messages.recent(private_msg("x").chat, 10)]
    assert "mm so tired, off to sleep" in texts and "[message deleted]" not in texts


async def test_no_recall_after_two_minutes(db, clock):
    t = RecallTransport()
    brain = Brain(["the exam is on Wednesday", "[[recall]]it's Thursday"])
    bus, _ = setup(db, clock, t, brain)
    await bus.publish(private_msg("what day is the exam", msg_id="1"))
    clock.advance(180)
    await bus.publish(private_msg("you sure?", msg_id="2"))
    assert "[You can take it back]" not in brain.prompts[1]
    assert t.recalled == [] and [m.text for m in t.sent] == ["the exam is on Wednesday", "it's Thursday"]


async def test_insight_wish_is_logged_and_not_acted_on(db, clock, tmp_path):
    t = RecallTransport()
    f = tmp_path / "r.jsonl"
    brain = Brain(["not like I won't show you my hand", "no way"])
    bus, messages, svc = setup(db, clock, t, brain, "log", str(f), want_svc=True)
    await bus.publish(private_msg("let me see", msg_id="1"))

    async def insight(msg, history, unprompted):
        svc._insight_recall[msg.chat.key] = "not like I won't show"
        return "[Think first] contradicts itself"
    svc._insight = insight
    clock.advance(30)
    await bus.publish(private_msg("so is that a yes or a no", msg_id="2"))
    assert t.recalled == [] and "[You just took a message back]" not in brain.prompts[1]
    assert '"think first"' in f.read_text(encoding="utf-8")


def test_log_only_insight_prompt_keeps_the_line_but_not_the_advice():
    from datetime import timezone
    from aichar.conversation import insight as ins
    p = ins.build_prompt(me="Finn", owner="Cap", who="Cap", history=[], text="yes or no", facts="", tz=timezone.utc,
                         recallable=["not like I won't show you my hand"], recall_log_only=True)
    assert "this is only logged" in p and "how to go on after taking it back" not in p and "[[recall: " in p


def test_insight_prompt_lists_recallable_lines_and_target_is_parsed():
    from datetime import timezone
    from aichar.conversation import insight as ins
    p = ins.build_prompt(me="Finn", owner="Cap", who="Cap", history=[], text="yes or no", facts="", tz=timezone.utc,
                         recallable=["huh it's not like I won't show you"])
    assert "can still take them back" in p and "huh it's not like I won't show you" in p and "[[recall: " in p
    assert "can still take them back" not in ins.build_prompt(me="Finn", owner="Cap", who="Cap", history=[], text="x", facts="",
                                           tz=timezone.utc)
    note, target = ins.recall_target("1. contradicts itself\n3. take it back, then say it clearly\n[[recall: ohno huh it's not like my hand]]")
    assert target == "ohno huh it's not like my hand" and "[[recall" not in note
    assert ins.recall_target("nothing wrong") == ("nothing wrong", "")


async def test_platform_without_recall_never_offers_it(db, clock, transport):
    brain = Brain(["the exam is on Wednesday", "ok"])
    bus, _ = setup(db, clock, transport, brain)
    await bus.publish(private_msg("what day is the exam", msg_id="1"))
    await bus.publish(private_msg("you sure?", msg_id="2"))
    assert "[You can take it back]" not in brain.prompts[1]
