"""Draft review: with review on, check the draft against the rule list before sending, replacing the earlier separate checks."""
import json
import random

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation import review as rv
from aichar.conversation.style import format_problems
from aichar.core.config import ConversationConfig, RouteConfig
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter
from aichar.llm_router.provider import LLMResult
from aichar.storage import LLMCallRepo, MessageRepo, StateRepo

from .conftest import llm_config, private_msg
from .test_humanlike import PERSONA

import pytest


@pytest.fixture(autouse=True)
def _skip_repeat_check(monkeypatch):
    """Tests the line-removal and rewrite flow; checking that repeat-class hits match earlier lines is tested separately in test_conversation.py."""
    monkeypatch.setattr(rv, "drop_unproven", lambda problems, earlier, own_recent=None: (problems, []))

RULES = "# Reply rules\n> note line (not in prompt)\n1. Do not repeat\n14. Always answer when they ask you something"


class Brain:
    """Returns draft when generating a reply and verdict (dict) during draft review; records review prompts."""

    def __init__(self, draft: str, verdict: dict, rewrite: str = "rewritten") -> None:
        self.draft, self.verdict, self.rewrite = draft, verdict, rewrite
        self.review_prompts: list[str] = []
        self.calls = 0

    async def complete(self, *, model, messages, max_tokens, temperature, timeout_s) -> LLMResult:
        self.calls += 1
        last = messages[-1].content if isinstance(messages[-1].content, str) else ""
        if "## Rules" in last:
            self.review_prompts.append(last)
            return LLMResult(json.dumps(self.verdict, ensure_ascii=False), 10, 5)
        if "[Rewrite]" in last:
            return LLMResult(self.rewrite, 10, 5)
        return LLMResult(self.draft, 10, 5)

    async def aclose(self):
        pass


def setup(db, clock, transport, tmp_path, brain, review=True):
    rules = tmp_path / "rules.md"
    rules.write_text(RULES, encoding="utf-8")
    cfg = llm_config()
    cfg.routes["reply_review"] = RouteConfig(models=["main"], retries=0)
    router = LLMRouter(config=cfg, providers={"p": brain}, calls=LLMCallRepo(db), clock=clock)
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0,
                              style_filter=True, review=review, review_rules_file=str(rules))
    bus = EventBus()
    ConversationService(bus=bus, transport=transport, router=router, messages=MessageRepo(db),
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {}), clock=clock, config=conf,
                        rng=random.Random(0), state=StateRepo(db))
    return bus


def test_rules_file_is_read_without_the_note_lines(tmp_path):
    p = tmp_path / "r.md"
    p.write_text(RULES, encoding="utf-8")
    text = rv.load_rules(str(p))
    assert "1. Do not repeat" in text and "note line" not in text
    assert rv.load_rules(str(tmp_path / "none.md")) == ""


def test_parse_review_output():
    assert rv.parse('{"ok": true}') == []
    assert rv.parse("total nonsense") == []  # unparseable output counts as no problem
    got = rv.parse('{"ok": false, "problems": [{"rule": 1, "where": "glad to hear it", "fix": "delete"}, {"rule": 6}]}')
    assert got == [{"rule": "1", "where": "glad to hear it", "fix": "delete", "before": ""}]  # entries without an original quote do not count
    assert rv.describe(got) == ["rule 1 “glad to hear it” -> delete"]


def test_delete_parts():
    p = [{"rule": "1", "where": "glad to hear it, what a relief", "fix": "delete"}]
    assert rv.delete_parts("glad to hear it, what a relief\nwatch your eyesight", p) == "watch your eyesight"
    assert rv.delete_parts("two pages isn't much, get some sleep once you're done", [{"rule": "6", "where": "get some sleep once you're done", "fix": "delete"}]) == "two pages isn't much"
    assert rv.delete_parts("something else", p) is None  # quote not found: hand off to rewrite


def test_format_problems_only_cover_format():
    assert format_problems("1. first\n2. second")
    assert format_problems("(shrugs) fine")
    assert not format_problems("glad to hear it, what a relief")  # meaning-level issues are not handled in code


async def test_review_deletes_the_offending_line(db, clock, transport, tmp_path):
    brain = Brain("glad to hear it, what a relief\nwatch your eyesight", {"ok": False, "problems": [{"rule": 4, "where": "glad to hear it, what a relief", "fix": "delete"}]})
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("the doctor said my eyesight got a bit worse"))
    assert [m.text for m in transport.sent] == ["watch your eyesight"]
    assert "1. Do not repeat" in brain.review_prompts[0] and "the doctor said my eyesight got a bit worse" in brain.review_prompts[0]
    assert "note line" not in brain.review_prompts[0]


async def test_review_asks_him_to_rewrite_when_it_is_not_just_a_deletion(db, clock, transport, tmp_path):
    brain = Brain("when did I say that", {"ok": False, "problems": [{"rule": 12, "where": "when did I say that",
                                                         "fix": "change it to admit you just brushed it off at the time"}]}, rewrite="I just brushed it off back then")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("why did you say you'd never heard of it"))
    assert [m.text for m in transport.sent] == ["I just brushed it off back then"]


async def test_review_never_leaves_a_question_unanswered(db, clock, transport, tmp_path):
    # when asked "why did you say you'd never heard of it", the answer must not be wiped out as repetition
    brain = Brain("I just said that casually while chatting with someone else", {"ok": False, "problems": [
        {"rule": 1, "where": "I just said that casually while chatting with someone else", "fix": "delete"}]}, rewrite="")  # if rewrite is also empty, send the first draft
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("why did you say you'd never heard of it?"))
    assert [m.text for m in transport.sent] == ["I just said that casually while chatting with someone else"]


async def test_review_may_drop_a_reply_to_a_plain_ack(db, clock, transport, tmp_path):
    brain = Brain("ok, food's going in the pan now", {"ok": False, "problems": [{"rule": 5, "where": "ok, food's going in the pan now", "fix": "delete"}]})
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("ok"))
    assert transport.sent == []


def test_too_thin():
    assert rv.too_thin("ok glad to hear it", "")
    assert rv.too_thin("ok glad to hear it, I thought you were ignoring me", "ok")
    assert rv.too_thin("ok", "")  # emptied out always counts as too thin
    assert not rv.too_thin("yeah that is annoying with finals piling up / maybe put it aside for now", "yeah that is annoying with finals piling up")
    assert not rv.too_thin("mm ok", "mm")  # originally very short, leaving one word does not count as over-deleted


async def test_deleting_down_to_one_word_goes_to_rewrite(db, clock, transport, tmp_path):
    # "ok glad to hear it" must not be trimmed down to just "ok"
    brain = Brain("ok glad to hear it, I thought you were really fed up with me", {"ok": False, "problems": [
        {"rule": 4, "where": "glad to hear it, I thought you were really fed up with me", "fix": "delete"}]}, rewrite="that's fine then, scared me for a second")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("not really, it's fine"))
    assert [m.text for m in transport.sent] == ["that's fine then, scared me for a second"]


async def test_thin_rewrite_that_comes_back_empty_sends_what_was_left(db, clock, transport, tmp_path):
    brain = Brain("ok glad to hear it, I thought you were really fed up with me", {"ok": False, "problems": [
        {"rule": 4, "where": "glad to hear it, I thought you were really fed up with me", "fix": "delete"}]}, rewrite="")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("not really, it's fine"))
    assert [m.text for m in transport.sent] == ["ok"]


async def test_deleted_to_nothing_when_not_just_an_ack_still_replies(db, clock, transport, tmp_path):
    # not a question and not just an ack: still reply even if wiped out (let it rewrite first)
    brain = Brain("I'm sitting by the river too, getting some air", {"ok": False, "problems": [
        {"rule": 5, "where": "I'm sitting by the river too, getting some air", "fix": "delete"}]}, rewrite="go lie down and rest a bit")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("I'm going to lie down in bed for a bit"))
    assert [m.text for m in transport.sent] == ["go lie down and rest a bit"]


async def test_format_problem_alone_goes_to_rewrite(db, clock, transport, tmp_path):
    brain = Brain("(shrugs) fine", {"ok": True}, rewrite="alright then")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("sounds good"))
    assert [m.text for m in transport.sent] == ["alright then"]


async def test_review_ok_sends_the_draft(db, clock, transport, tmp_path):
    brain = Brain("just got home", {"ok": True})
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("where are you"))
    assert [m.text for m in transport.sent] == ["just got home"]


def test_question_endings_are_counted_by_the_program():
    own = ["what did you order?", "did your takeout arrive yet?"]
    assert any("question" in p for p in format_problems("is that enough?", own_recent=own))
    assert not any("question" in p for p in format_problems("is that enough?", own_recent=["what did you order?", "ok"]))  # a single ordinary question does not count
    assert not format_problems("plenty, I eat a lot", own_recent=own)


def test_deleting_leaves_no_double_spaces():
    assert rv.delete_parts("yeah just watch your diet nothing serious", [{"rule": "6", "where": "just watch your diet", "fix": "delete"}]) == "yeah nothing serious"


async def test_challenge_without_question_mark_is_still_answered(db, clock, transport, tmp_path):
    # when they ask "for real?", "for real, I remembered" must not be wiped out as repetition
    brain = Brain("for real, I remembered", {"ok": False, "problems": [{"rule": 1, "where": "for real, I remembered", "fix": "delete"}]},
                  rewrite="")  # if wiped out, rewrite first; only send the first draft if the rewrite is also empty
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("for real?"))
    assert [m.text for m in transport.sent] == ["for real, I remembered"]


def test_what_counts_as_being_asked():
    from aichar.conversation.common import _asked
    for s in ("for real?", "are you sure?", "really?", "what did you say?", "why did you say that?", "what time was it?"):
        assert _asked(s), s
    for s in ("ok", "okok", "I'm going to go eat"):
        assert not _asked(s), s


def test_rule_title_and_feedback_note():
    rules = "## Restraint\n5. Do not report on yourself back to back: it already did in the last two or three messages. **Exception**: they asked\n13. Always answer when they ask you something"
    assert rv.rule_title(rules, "5") == "Do not report on yourself back to back"
    assert rv.rule_title(rules, "9") == ""
    note = rv.feedback_note([{"where": "just woke up over here, still lazing in bed", "why": "Do not report on yourself back to back"}])
    assert "[You just held back]" in note and "just woke up over here" in note and "nobody saw them" in note
    assert rv.feedback_note([]) == ""


async def test_blocked_line_is_told_to_him_next_turn(db, clock, transport, tmp_path):
    # self-reporting gets cut most often and repeats on the next turn; tell it next turn what was cut
    brain = Brain("yeah go eat then\nI also poked around the thrift shop this afternoon",
                  {"ok": False, "problems": [{"rule": 1, "where": "I also poked around the thrift shop this afternoon", "fix": "delete"}]})
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("I'm about to have lunch", msg_id="1"))
    assert [m.text for m in transport.sent] == ["yeah go eat then"]
    await bus.publish(private_msg("just finished eating", msg_id="2"))
    assert "[You just held back]" in brain.review_prompts[1] and "thrift shop" in brain.review_prompts[1]


async def test_fallback_to_draft_is_not_told_as_blocked(db, clock, transport, tmp_path):
    # fell back to the first draft after wiping out: that line was actually sent, so do not tell it they did not see it
    brain = Brain("I just said that off the cuff", {"ok": False, "problems": [{"rule": 1, "where": "I just said that off the cuff", "fix": "delete"}]},
                  rewrite="")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("why did you say that?", msg_id="1"))
    await bus.publish(private_msg("oh", msg_id="2"))
    assert all("[You just held back]" not in p for p in brain.review_prompts)


def test_review_prompt_keeps_the_not_ai_setting():
    text = rv.build_prompt(me="Finn", who="A", now="11-25 09:41", rules="1. x", material="", said="", chat="",
                           incoming="do you know Finn is an AI?", draft="what AI, I'm Finn", fmt="")
    assert "does not know about being an AI" in text and "Never turn that into admitting it" in text


def test_wants_more_is_recognised():
    from aichar.conversation.common import _WANTS_MORE
    for t in ("so short...", "can you introduce yourself?", "you know that reply is way too short and dry, right?", "say a bit more", "that's it? say more"):
        assert _WANTS_MORE.search(t), t
    for t in ("what are you doing", "let's leave it at that", "recommend a movie"):
        assert not _WANTS_MORE.search(t), t


async def test_wants_more_note_goes_into_the_prompt(db, clock, transport, tmp_path):
    brain = Brain("I do some design work on the side and fix computers too", {"ok": True})
    seen = []
    orig = brain.complete

    async def spy(**kw):
        seen.append(kw["messages"][-1].content)
        return await orig(**kw)
    brain.complete = spy
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("so short..."))
    assert any("[They want more]" in s for s in seen)


async def test_review_rewrite_may_not_invent_a_lookup(db, clock, transport, tmp_path):
    # when review tells it to give tomorrow's weather in Lisbon directly, the rewrite must not make up a result
    brain = Brain("I really can't check that, check the weather on your phone",
                  {"ok": False, "problems": [{"rule": 8, "where": "I really can't check that", "fix": "change it to give the weather directly"}]},
                  rewrite="just checked the forecast, no rain in Lisbon tomorrow, sunny")
    bus = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("can you check if it's going to rain in Lisbon tomorrow?"))
    assert [m.text for m in transport.sent] == ["I really can't check that, check the weather on your phone"]
