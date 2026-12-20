"""Owner commands (tell/contact/mute/tasks), blocking false sent claims, shared links, auto-opening links, and image description for image files."""
import json
import random

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.conversation import orders as om
from aichar.conversation.advisor import Advice
from aichar.conversation.rules import OwnerRules
from aichar.core.config import ConversationConfig, RouteConfig
from aichar.core.events import Segment
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter
from aichar.llm_router import ChatMessage
from aichar.llm_router.provider import LLMResult
from aichar.storage import LLMCallRepo, MessageRepo, StateRepo

from .conftest import llm_config, private_msg
from .test_humanlike import PERSONA
from .test_tools import OWNER

FRIEND = "2002"


class Brain:
    """Fake model replying based on prompt content: rule checks, messages to others, reporting back to the owner, and normal replies."""

    def __init__(self, first: str, after: str = "sent it, apologized to him", to_friend: str = "I'm sorry I forgot to remind you yesterday, my bad",
                 rewrite: str = "not sent yet") -> None:
        self.first, self.after, self.to_friend, self.rewrite = first, after, to_friend, rewrite
        self.calls: list[str] = []

    async def complete(self, *, model, messages, max_tokens, temperature, timeout_s) -> LLMResult:
        last = messages[-1].content if isinstance(messages[-1].content, str) else ""
        self.calls.append(last)
        if "Decide whether it gives" in last:
            return LLMResult('{"add": [], "remove": []}', 10, 5)
        if "wants you to write to" in last:
            return LLMResult(self.to_friend, 10, 5)
        if "just answered:" in last:
            return LLMResult("Robin replied, said it's fine", 10, 5)
        if "[You just " in last:
            return LLMResult(self.after, 10, 5)
        if "[Rewrite]" in last:
            return LLMResult(self.rewrite, 10, 5)
        return LLMResult(self.first, 10, 5)


class People:
    def people(self, platform):
        return [(FRIEND, "Robin")]

    async def assess(self, msg, context=""):
        return Advice()

    async def after_reply(self, msg, text):
        pass


def setup(db, clock, transport, tmp_path, brain, **kw):
    cfg = llm_config()
    cfg.routes["owner_rules"] = RouteConfig(models=["main"], retries=0)
    router = LLMRouter(config=cfg, providers={"p": brain}, calls=LLMCallRepo(db), clock=clock)
    rules = OwnerRules(path=tmp_path / "rules.md", router=router, clock=clock)
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    bus = EventBus()
    svc = ConversationService(bus=bus, transport=transport, router=router, messages=MessageRepo(db),
                              prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock,
                              config=conf, rng=random.Random(0), state=StateRepo(db), rules=rules,
                              advisor=People(), **kw)
    return bus, svc, rules


def sent_to(transport, who):
    return [m.text for m in transport.sent if m.chat.chat_id == who]


async def test_send_order_really_sends_and_owner_hears_the_result(db, clock, transport, tmp_path):
    brain = Brain("ok I'll go\n[[tell: Robin | apologize for forgetting to remind him to study yesterday]]")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("go apologize to Robin about yesterday", sender=OWNER, msg_id="1"))
    assert sent_to(transport, FRIEND) == ["I'm sorry I forgot to remind you yesterday, my bad"]
    owner = sent_to(transport, OWNER)
    assert owner and not any("[[" in t for t in owner)  # Commands are not sent to the owner
    assert any("[You just " in c and "sent to Robin" in c for c in brain.calls)
    assert any("apologize for forgetting to remind him to study yesterday" in c for c in brain.calls)  # The owner's intent is included in the prompt for Robin
    book = await StateRepo(db).get(om.BOOK_KEY)
    assert book[-1]["to"] == FRIEND and book[-1]["sent"].startswith("I'm sorry I forgot to remind you yesterday")


async def test_friend_reply_is_reported_to_owner(db, clock, transport, tmp_path):
    brain = Brain("[[tell: Robin | ask how he is feeling today]]")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("go ask Robin how he is feeling", sender=OWNER, msg_id="1"))
    n = len(sent_to(transport, OWNER))
    await bus.publish(private_msg("doing alright, I'm fine", sender=FRIEND, msg_id="2"))
    for t in list(svc._bg):
        await t
    assert len(sent_to(transport, OWNER)) == n + 1 and "Robin replied" in sent_to(transport, OWNER)[-1]
    assert any("doing alright, I'm fine" in c and "just answered:" in c for c in brain.calls)


async def test_claiming_sent_without_order_is_blocked(db, clock, transport, tmp_path):
    brain = Brain("on it, stop rushing me\n(switching to Robin) Robin, sorry", rewrite="not sent yet, want me to send it now?")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("what are you waiting for, go already", sender=OWNER, msg_id="1"))
    owner = sent_to(transport, OWNER)
    assert sent_to(transport, FRIEND) == []
    assert not any("switching" in t or "on it" in t for t in owner) and any("not sent yet" in t for t in owner)


async def test_role_play_line_is_dropped_even_after_rewrite_fails(db, clock, transport, tmp_path):
    brain = Brain("(switching to Robin) Robin, sorry\nyeah", rewrite="sent it, he hasn't answered")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("and then?", sender=OWNER, msg_id="1"))
    owner = sent_to(transport, OWNER)
    assert owner and not any("switching" in t or "sent it" in t for t in owner)


async def test_mute_order_blocks_replies_and_can_be_lifted(db, clock, transport, tmp_path):
    brain = Brain("[[mute: Robin]]", after="ok, I'll ignore him")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("ignore Robin from now on", sender=OWNER, msg_id="1"))
    assert rules.muted(FRIEND)
    before = len(transport.sent)
    await bus.publish(private_msg("you there?", sender=FRIEND, msg_id="2"))
    assert len(transport.sent) == before  # Read only, no reply
    assert svc.mode_for(private_msg("x", sender=OWNER)) == "reply"  # The owner is not blocked
    brain.first, brain.after = "[[unmute: Robin]]", "ok"
    await bus.publish(private_msg("you can talk to Robin again", sender=OWNER, msg_id="3"))
    assert not rules.muted(FRIEND)


async def test_later_order_and_task_list(db, clock, transport, tmp_path):
    brain = Brain("[[contact: Robin | ask tonight if he finished his homework | 2026-11-15 23:00]]", after="noted")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("ask Robin about his homework at 11 tonight", sender=OWNER, msg_id="1"))
    assert sent_to(transport, FRIEND) == []
    assert rules.reach_tasks() == []  # Not time yet
    assert [t["to"] for t in rules.reach_tasks(due_only=False)] == [FRIEND]
    clock.advance(hours=2.5)
    assert [t["to"] for t in rules.reach_tasks()] == [FRIEND]
    brain.first, brain.after = "[[tasks]]", "one thing still pending"
    await bus.publish(private_msg("can you check on the things I asked you to do", sender=OWNER, msg_id="2"))
    assert any("[Things Cap asked you to do]" in c and "finished his homework" in c for c in brain.calls)


async def test_unknown_person_is_not_guessed(db, clock, transport, tmp_path):
    brain = Brain("[[tell: Alex | say hello]]", after="who is Alex")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("say hello to Alex", sender=OWNER, msg_id="1"))
    assert [m.chat.chat_id for m in transport.sent] == [OWNER]
    assert any("not clear which of the people you know this is" in c for c in brain.calls)


async def test_others_cannot_give_orders(db, clock, transport, tmp_path):
    brain = Brain("[[tell: Robin | hello]]")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("send Robin a message for me", sender="3003", msg_id="1"))
    assert sent_to(transport, FRIEND) == [] and not any("[[" in m.text for m in transport.sent)


def test_resolve():
    people = [("2002", ["Robin", "Kiwi."]), ("3003", ["NeMo"]), ("4004", ["Robinnie"])]
    assert om.resolve("nemo", people) == ("3003", "NeMo")
    assert om.resolve("kiwi", people) == ("2002", "Robin")
    assert om.resolve("Robin", people) == ("2002", "Robin")  # Exact match takes priority
    assert om.resolve("Rob", people).startswith("many:")
    assert om.resolve("Rob", people[:2]) == ("2002", "Robin")  # A short form of the name is enough when only one person fits
    assert om.resolve("Alex", people) == "none"
    assert om.resolve("123456789", people) == ("123456789", "123456789")
    assert om.find_orders("ok\n[[tell: NeMo | apologize]][[ignore: x]]") == [("tell", ["NeMo", "apologize"]), ("mute", ["x"])]




class FakeWeb:
    def __init__(self):
        self.read = []

    async def read_link(self, url):
        self.read.append(url)
        return f"[You just opened the link they sent: {url}]Video: Kittens Fighting Over a Cardboard Box"


async def test_links_are_opened_automatically(db, clock, transport, tmp_path):
    brain = Brain("haha poor kitten")
    web = FakeWeb()
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain, web=web)
    await bus.publish(private_msg("[Kittens Fighting Over a Cardboard Box] https://youtu.be/abc1234", sender=OWNER, msg_id="1"))
    assert web.read == ["https://youtu.be/abc1234"]
    assert any("Video: Kittens Fighting Over a Cardboard Box" in c for c in brain.calls)


class FakeVision:
    def __init__(self):
        self.seen = []

    async def see(self, rid, sticker=False):
        return None

    async def see_bytes(self, key, data, ctype):
        self.seen.append((key, ctype))
        return "a small fox keychain", False


async def test_image_file_goes_to_vision_and_audio_is_marked(db, clock, transport, tmp_path):
    async def fetch_file(chat, data, max_bytes):
        return b"img"

    transport.fetch_file = fetch_file
    brain = Brain("looks cool")
    vision = FakeVision()
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain, vision=vision)
    msg = private_msg("", sender=OWNER, msg_id="1")
    import dataclasses
    msg = dataclasses.replace(msg, segments=(Segment("file", {"name": "a.png", "file_id": "f1", "size": 3}),
                                             Segment("file", {"name": "song.flac", "file_id": "f2", "size": 3})))
    await bus.publish(msg)
    assert vision.seen == [("file:f1", "image/png")]
    last = brain.calls[-1]
    assert "a small fox keychain" in last and "audio file" in last


async def test_typed_image_placeholder_is_never_sent(db, clock, transport, tmp_path):
    brain = Brain("[image]\nsketched it like this, turned out okay")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    await bus.publish(private_msg("let me see", sender=OWNER, msg_id="1"))
    assert [m.text for m in transport.sent] == ["sketched it like this, turned out okay"]
    assert om.drop_placeholders("[sticker: smirk]\nhaha [image] look") == "haha  look"


class FakeWork:
    def __init__(self):
        self.drawn = []

    def can_draw(self):
        return True

    async def draw_for_owner(self, chat, what, again=False):
        self.drawn.append(what)
        return "- draw: started drawing (about a minute or two); the program will send it automatically when ready, not sent yet."

    async def consider(self, msg, history):
        return ""

    async def maybe_share(self, chat, text):
        return False


async def test_draw_order_really_queues_a_drawing(db, clock, transport, tmp_path):
    brain = Brain("hold on\n[[draw: that crooked maple tree by the river in the afternoon, watercolor]]", after="hold on, I'll draw it for you")
    work = FakeWork()
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain, work=work)
    await bus.publish(private_msg("draw it and show me", sender=OWNER, msg_id="1"))
    assert work.drawn == ["that crooked maple tree by the river in the afternoon, watercolor"]
    assert any("[[draw: what]]" in c for c in brain.calls)  # Prompt includes this command when drawing is enabled
    assert [m.text for m in transport.sent] == ["hold on, I'll draw it for you"]


async def test_recalled_message_is_dropped_and_marked(db, clock, transport, tmp_path):
    from aichar.core.events import MessageRecalled
    from aichar.storage import MessageRepo
    brain = Brain("here")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    msg = private_msg("typo, don't look", sender=OWNER, msg_id="77")
    await svc.on_recall(MessageRecalled(msg.chat, OWNER, "77"))  # Recall notice arrives first (or recalled while still queued)
    await bus.publish(msg)
    assert transport.sent == []  # All messages in this turn were recalled: do not reply
    await MessageRepo(db).add(msg.chat, role="user", sender_id=OWNER, sender_name="", text="something said by mistake", segments=(),
                              platform_msg_id="78", created_at=msg.sent_at)
    await svc.on_recall(MessageRecalled(msg.chat, OWNER, "78"))
    rows = await MessageRepo(db).recent(msg.chat, 5)
    assert any(r.text == "[message deleted]" for r in rows) and not any(r.text == "something said by mistake" for r in rows)


async def test_backfill_pulls_offline_messages_once(db, clock, transport, tmp_path):
    from datetime import timedelta
    from aichar.storage import MessageRepo
    brain = Brain("here")
    bus, svc, rules = setup(db, clock, transport, tmp_path, brain)
    chat = private_msg("x", sender=FRIEND).chat
    old = private_msg("yesterday's message", sender=FRIEND, msg_id="1", at=clock.now() - timedelta(hours=30))
    known = private_msg("already in db", sender=FRIEND, msg_id="2", at=clock.now() - timedelta(hours=3))
    new1 = private_msg("are you there?", sender=FRIEND, msg_id="3", at=clock.now() - timedelta(hours=2))
    new2 = private_msg("reply to me", sender=FRIEND, msg_id="4", at=clock.now() - timedelta(hours=1))
    await MessageRepo(db).add(chat, role="user", sender_id=FRIEND, sender_name="Robin", text=known.text, segments=(),
                              platform_msg_id="2", created_at=known.sent_at)

    async def fetch_history(chat_type, peer_id, limit):
        return [old, known, new1, new2] if peer_id == FRIEND else []

    async def friend_ids():
        return [FRIEND]

    transport.fetch_history = fetch_history
    transport.friend_ids = friend_ids
    assert await svc.backfill() == 2  # Only backfill the two messages newer than the latest in db; skip 30-hour-old and existing ones
    assert await svc.backfill() == 0  # Backfill runs only once per startup
    texts = [m.text for m in await MessageRepo(db).recent(chat, 10)]
    assert texts == ["already in db", "are you there?", "reply to me"]


async def test_each_reply_leaves_a_turn_record(db, clock, transport, tmp_path):
    # Record one trace per reply turn (first draft, each check, final output), stored daily and kept for a few days
    from aichar.conversation.turnlog import TurnLog
    bus, svc, _ = setup(db, clock, transport, tmp_path, Brain("just got home\n- list item one"))
    folder = tmp_path / "turns"
    (folder).mkdir()
    (folder / "2000-01-01.jsonl").write_text("{}\n", encoding="utf-8")  # Very old entry: gets pruned
    svc._turnlog = TurnLog(str(folder), keep_days=7)
    await bus.publish(private_msg("where are you", sender=FRIEND))
    files = sorted(folder.glob("*.jsonl"))
    assert [p.name for p in files] == [f"{clock.now():%Y-%m-%d}.jsonl"]
    rec = json.loads(files[0].read_text(encoding="utf-8").splitlines()[-1])
    assert rec["incoming"] == "where are you" and rec["outcome"] == "sent"
    assert rec["draft"] == "just got home\n- list item one" and rec["sent"]
    assert "notes" in rec and isinstance(rec["steps"], list)


def test_turn_record_is_off_without_a_folder():
    from aichar.conversation import turnlog
    log_ = turnlog.TurnLog("")
    assert not log_.enabled and log_.begin(None) is None
    turnlog.note("x", a=1)  # Does nothing and raises no error when tracing is off
