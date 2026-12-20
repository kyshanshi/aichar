"""Command understanding, recall facts, and post-send lookback."""
import json

import pytest

from aichar.conversation import lookback
from aichar.conversation.rules import _IGNORE
from aichar.conversation.service import _CONDITIONAL
from aichar.conversation.style import recall_claim

from .conftest import private_msg
from .test_self_recall import Brain, RecallTransport, setup
from .test_work import Brain as WorkBrain, make


# ------------------------------------------------------------------ cancelling and digging up old drawings
def _intent(**kw):
    return {"want_quote": "", "work": False, "kind": "image", "tier": "normal", "title": "", "brief": "", "use_files": False,
            "cancel": False, "redo": False, "fix": "", "existing": 0, **kw}


async def _queued(repo, clock, title="orange cat"):
    return await repo.add(platform="fake", chat_type="private", chat_id="2002", requester_id="2002", requester_name="Robin",
                          tier="normal", kind="image", title=title, brief="draw" + title, status="queued", files=[], now=clock.utcnow())


async def test_cancel_drops_the_queued_drawing(db, clock, tmp_path):
    svc, *_ = make(db, clock, tmp_path, WorkBrain(intent=_intent(cancel=True)))
    tid = await _queued(svc._repo, clock)
    note = await svc.consider(private_msg("never mind, no need to draw it", sender="2002"), [])
    assert "no longer needed" in note and (await svc._repo.get(tid)).status == "dropped"


async def test_other_plans_do_not_cancel_the_drawing(db, clock, tmp_path):
    svc, *_ = make(db, clock, tmp_path, WorkBrain(intent=_intent(cancel=False)))
    tid = await _queued(svc._repo, clock)
    assert await svc.consider(private_msg("never mind, I'm not going out today", sender="2002"), []) == ""
    assert (await svc._repo.get(tid)).status == "queued"


async def test_dropped_while_drawing_is_not_sent(db, clock, tmp_path):
    svc, *_ = make(db, clock, tmp_path, WorkBrain(spec={"title": "cat", "prompt": "p", "shape": "square", "caption": "cat"}))
    sent = []

    class Wire:
        async def send_image(self, chat, path):
            sent.append(path)
            return True
    svc._transport = Wire()
    tid = await _queued(svc._repo, clock)

    async def drawer(prompt):
        await svc._repo.update(tid, clock.utcnow(), status="dropped")  # peer cancels halfway through drawing
        return b"png"
    svc._drawer = drawer
    await svc.tick()
    assert sent == [] and (await svc._repo.get(tid)).status == "dropped"


async def test_resend_is_matched_by_program_without_model(db, clock, tmp_path):
    brain = WorkBrain(intent=_intent())
    svc, *_ = make(db, clock, tmp_path, brain)
    tid = await _queued(svc._repo, clock, "old maple tree by the river")
    out = svc._root / "x" / "old maple tree by the river.png"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"png")
    await svc._repo.update(tid, clock.utcnow(), status="done", output=str(out), workdir=str(out.parent))
    assert "dig it out and send it again" in await svc.consider(private_msg("send me that maple tree you drew again", sender="2002"), [])
    assert brain.calls == []
    assert await svc._match_drawn(private_msg("send me a picture again", sender="2002"), "send me a picture again") == ""  # does not say which one: do not guess


# ------------------------------------------------------------------ standing rules
@pytest.mark.parametrize("text,drop", [("ignore Nora", True), ("don't reply to NeMo", True), ("ignore Dot from now on", True),
                                       ("don't talk in the group", False), ("don't delete messages", False), ("don't act like nothing happened when someone is mad", False)])
def test_ignore_someone_is_not_a_plain_rule(text, drop):
    assert bool(_IGNORE.search(text)) is drop


@pytest.mark.parametrize("text,hit", [("if NeMo messages you, tell him I'm in class", True), ("don't tell NeMo I'm back yet", True),
                                      ("tell NeMo for me\nnever mind, no need", True), ("go apologize to NeMo", False), ("tell Nora happy birthday for me", False)])
def test_conditional_orders_are_checked_first(text, hit):
    assert bool(_CONDITIONAL.search(text)) is hit


# ------------------------------------------------------------------ false recall claims
@pytest.mark.parametrize("text,hit", [("deleted it, never mind", True), ("ok, I unsent it", True), ("just deleted the last one", True), ("I've deleted it", True),
                                      ("what did you delete?", False), ("didn't delete anything", False), ("not deleting it", False), ("can't delete it", False), ("deleted?", False),
                                      ("he probably deleted yours", False)])
def test_recall_claim(text, hit):
    assert bool(recall_claim(text)) is hit


async def test_saying_recalled_without_recalling_is_rewritten(db, clock):
    t = RecallTransport()
    brain = Brain(["ok, I unsent it", "can't delete that one, just pretend you didn't see it"])
    bus, _ = setup(db, clock, t, brain)
    await bus.publish(private_msg("delete your last message", msg_id="1"))
    assert [m.text for m in t.sent] == ["can't delete that one, just pretend you didn't see it"]
    assert "[About deleting messages]" in brain.prompts[0]


async def test_still_lying_about_recall_falls_back_to_the_truth(db, clock):
    t = RecallTransport()
    bus, _ = setup(db, clock, t, Brain(["ok, I unsent it", "deleted it, deleted it"]))
    await bus.publish(private_msg("delete your last message", msg_id="1"))
    assert [m.text for m in t.sent] == ["can't delete messages"]


# ------------------------------------------------------------------ post-send lookback
def _raw(**kw):
    return json.dumps({"wrong": True, "kind": "fact", "quote": "English", "against": "I have a math exam tomorrow", "correct": "math will be fine", **kw}, ensure_ascii=False)


CHAT = "11-30 10:00 NeMo: I have a math exam tomorrow"


def test_lookback_needs_real_quotes():
    assert lookback.parse(_raw(), "English will be fine", CHAT)["correct"] == "math will be fine"
    assert lookback.parse(_raw(quote="physics"), "English will be fine", CHAT) is None  # cannot quote the wrong words
    assert lookback.parse(_raw(against="you said you won't eat"), "English will be fine", CHAT) is None  # cannot point to a contradicting line
    assert lookback.parse(_raw(correct=""), "English will be fine", CHAT) is None  # no corrected wording
    assert lookback.parse(_raw(correct="English will be fine"), "English will be fine", CHAT) is None
    assert lookback.parse(_raw(kind="tone"), "English will be fine", CHAT) is None
    assert lookback.parse(_raw(wrong=False), "English will be fine", CHAT) is None
    assert lookback.parse("not json", "English will be fine", CHAT) is None


@pytest.mark.parametrize("text,worth", [("yeah", False), ("what's so funny", False), ("6605", True), ("just finished eating out", True), ("you're overthinking it", False)])
def test_lookback_is_skipped_for_small_talk(text, worth):
    assert lookback.worth(text) is worth


@pytest.mark.parametrize("mode,seen,recalled,texts", [
    ("log", False, [], ["English will be fine"]), ("on", False, [101], ["English will be fine", "math will be fine"]), ("on", True, [], ["English will be fine"])])
async def test_lookback_only_records_unless_on_and_unseen(db, clock, tmp_path, mode, seen, recalled, texts):
    t = RecallTransport()
    f = tmp_path / "r.jsonl"
    bus, messages, svc = setup(db, clock, t, Brain(["English will be fine"]), mode, str(f), want_svc=True)
    await bus.publish(private_msg("I have a math exam tomorrow", msg_id="1"))
    chat = private_msg("x").chat

    async def judge(*a, **k):
        if seen:
            clock.advance(1)
            svc._note_seen(chat)  # new message arrived from peer during check
        return {"kind": "fact", "quote": "English", "against": "math", "correct": "math will be fine"}
    svc._look_back = judge
    svc._mine[chat.key]["since"] += 1  # fake clock gives send and receive the same timestamp, shift by one second
    clock.advance(3)
    await svc._look_back_after(chat, "Robin", "English will be fine", [], "I have a math exam tomorrow")
    assert t.recalled == recalled and [m.text for m in t.sent] == texts
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    assert rows and rows[0]["where"] == "look back: fact"




# ------------------------------------------------------------------ asking about looks, drawings never made
def test_trim_look_keeps_two_parts():
    from aichar.conversation.style import trim_look
    long = "short black hair, not very tall, a few freckles on my face, wearing round glasses"
    assert trim_look("what do you look like", long) == "short black hair, not very tall"
    assert trim_look("what are you doing", long) == long
    assert trim_look("what do you look like", "just a regular person, nothing special") == "just a regular person, nothing special"


@pytest.mark.parametrize("text,missing", [("I used that horse you drew for me last week as my avatar", True), ("where's that dragon you drew yesterday", True),
                                          ("I really like that maple tree you drew", False), ("what have you drawn lately", False), ("how is your drawing coming along", False)])
async def test_unknown_drawing_is_pointed_out(db, clock, tmp_path, text, missing):
    svc, *_ = make(db, clock, tmp_path, WorkBrain())
    tid = await _queued(svc._repo, clock, "old maple tree by the river")
    await svc._repo.update(tid, clock.utcnow(), status="done", output=str(svc._root / "old maple tree by the river.png"))
    from aichar.core.events import ChatRef
    note = await svc.drawn_note(ChatRef("fake", "private", "2002"), text, [])
    assert ("[Never drawn]" in note) is missing


@pytest.mark.parametrize("text,hit", [("once NeMo replies to you, tell him I'm free this weekend", True), ("if NeMo messages you, tell him I'm in class", True),
                                      ("go tell NeMo I'm free this weekend", False), ("go tell Nora too", False)])
def test_not_yet_is_never_done_now(text, hit):
    from aichar.conversation.service import _NOT_YET
    assert bool(_NOT_YET.search(text)) is hit


@pytest.mark.parametrize("text,undo", [("don't unsend messages", False), ("you can talk in the group again", True), ("go back to calling me Cap", True), ("forget that one", True)])
def test_rules_are_removed_only_when_told_so(text, undo):
    from aichar.conversation.rules import _UNDO
    assert bool(_UNDO.search(text)) is undo


def test_review_does_not_strip_a_self_introduction():
    from aichar.conversation.reviewing import not_about_self
    found = [{"rule": "5", "where": "a"}, {"rule": "item 19", "where": "b"}, {"rule": "12", "where": "c"}, {"rule": "15", "where": "d"}]
    assert [p["rule"] for p in not_about_self("can you introduce yourself", found)] == ["12", "15"]
    assert not_about_self("what are you up to today", found) == found


def test_own_body_action_is_dropped_when_not_interacting():
    from aichar.conversation.actions import keep_own
    assert keep_own("(sighs) no, that's not what I meant", False) == "no, that's not what I meant"
    assert keep_own("1450 (or so)", False) == "1450 (or so)"
    assert keep_own("(tilts head) quit it", True) == "(tilts head) quit it"


# ------------------------------------------------------------------ task gone: hide old promises from every step
async def test_dead_drawing_promises_never_reach_the_model_again(db, clock):
    from .test_drawing_orders_and_actions import NoWork
    for open_ in (False, True):
        t = RecallTransport()
        brain = Brain(["yeah"])
        bus, messages, svc = setup(db, clock, t, brain, want_svc=True)
        svc._work = NoWork(open_)
        chat = private_msg("x").chat
        from aichar.core.events import Segment
        await messages.add(chat, role="assistant", sender_id="self", sender_name="Finn", text="yeah\nI'll draw the kitten and send you the drawing once it's done",
                           segments=(Segment.text("x"),), platform_msg_id="", created_at=clock.utcnow())
        rows = await svc._live_history(chat, chat.chat_id, await messages.recent(chat, 5))
        assert ("kitten" in rows[-1].text) is open_ and rows[-1].text.startswith("yeah")
    assert "kitten" in (await messages.recent(chat, 5))[-1].text  # database unchanged


def test_dead_thought_is_dropped():
    from aichar.conversation.style import drop_dead_talk, drop_dead_thought
    note = ("1. Cap said “ok”.\n2. Confirmed in the log: Finn promised to draw the kitten and send the drawing once it's done, still hasn't sent it; after Cap asked for the area, it checked again.\n3. No need to explain again. You can reply naturally and follow up on the kitten you promised to draw (like saying you'll send the drawing once it's done). Keep it brief, one or two sentences is enough.")
    out = drop_dead_thought(note)
    assert "kitten" not in out and "checked again" in out and "one or two sentences" in out and out.count("\n") == 2
    for line in ("finished a sketch today, so tired", "sketching the tree outside the window", "I saw your picture", "the cat ran off again"):
        assert drop_dead_talk(line) == line
