"""Work tasks: making slides or documents for people, and receiving and reading files they send.
Uses a fake model, fake clock, and temporary workspace; connects to no platform and calls no real model."""
import json
from datetime import timedelta
from pathlib import Path

from aichar.core.config import LLMConfig, ModelConfig, ProviderConfig, RouteConfig, WorkConfig
from aichar.core.events import ChatRef, Segment, segments_to_text
from aichar.llm_router import LLMRouter
from aichar.llm_router.provider import LLMResult
from aichar.storage import LLMCallRepo, WorkRepo
from aichar.work import WorkService
from aichar.work import files as wf
from aichar.work.make import make_docx, make_pptx

from .conftest import private_msg

OWNER = "1000"
PPT = {"title": "dolphin habits", "slides": [{"title": "Social life", "bullets": ["Pods of five to ten", "Led by a leader"]}]}


class Brain:
    """Fake model: returns intent when deciding whether to take a work task, and spec when writing content. Records every call."""

    def __init__(self, intent=None, spec=None):
        self.intent = intent or {"work": True, "kind": "ppt", "tier": "normal", "title": "Dolphin PPT",
                                 "brief": "Make a PPT about dolphin habits", "use_files": False, "cancel": False}
        self.spec = spec if spec is not None else PPT
        self.calls: list[str] = []

    async def complete(self, *, model, messages, max_tokens, temperature, timeout_s, extra=None):
        text = messages[-1].content
        kind = "intent" if "is the other person asking" in text else "write"
        self.calls.append(kind)
        return LLMResult(json.dumps(self.intent if kind == "intent" else self.spec, ensure_ascii=False), 10, 10)

    async def aclose(self):
        pass


class Wire:
    """Fake chat platform: records sent files; returns prepared bytes on download."""

    def __init__(self, raw: bytes = b"", ok: bool = True):
        self.sent: list[tuple[str, str]] = []
        self.raw, self.ok = raw, ok

    async def fetch_file(self, chat, data, max_bytes):
        return self.raw if len(self.raw) <= max_bytes else None

    async def send_file(self, chat, path, name=""):
        self.sent.append((chat.key, path))
        return self.ok


class Mouth:
    def __init__(self):
        self.said: list[str] = []

    async def speak(self, chat, who, instruction):
        self.said.append(instruction)
        return True


class Life:
    def __init__(self, why=""):
        self.why = why

    def busy(self):
        return self.why


class Feel:
    def __init__(self, energy=0.8):
        self.energy, self.efforts = energy, []

    async def snapshot(self):
        return {"energy": self.energy}

    async def note_work(self, effort):
        self.efforts.append(effort)
        self.energy -= effort
        return self.energy


def make(db, clock, tmp_path, brain=None, wire=None, life=None, feel=None, **cfg):
    brain = brain or Brain()
    routes = {r: RouteConfig(models=["m"], retries=0) for r in ("work_intent", "work_normal", "work_full")}
    llm = LLMConfig(providers={"p": ProviderConfig(base_url="http://x/v1", api_key_env="X")},
                    models={"m": ModelConfig(provider="p", model="m")}, routes=routes)
    router = LLMRouter(config=llm, providers={"p": brain}, calls=LLMCallRepo(db), clock=clock)
    conf = WorkConfig(enabled=True, workspace=str(tmp_path / "server"), **{"image_model": "fake-image", **cfg})
    svc = WorkService(repo=WorkRepo(db), router=router, clock=clock, config=conf, owner_ids={"fake": OWNER},
                      owner_title="Cap", persona_name="Finn", transport=wire or Wire(), life=life, emotion=feel or Feel())
    mouth = Mouth()
    svc.bind(mouth)
    return svc, brain, mouth


def friend(text, i=1, sender="2001", at=None):
    return private_msg(text, msg_id=str(i), sender=sender, at=at)


# ------------------------------------------------------------------ files
def test_paths_stay_inside_the_workspace_and_never_overwrite(tmp_path):
    root = tmp_path / "server"
    root.mkdir()
    assert wf.inside(root / "a" / "b.txt", root) and not wf.inside(root / ".." / "x.txt", root)
    assert not wf.inside(tmp_path / "server2" / "x", root)
    assert "/" not in wf.safe_name("../../a:b?.pptx") and "\\" not in wf.safe_name("..\\x.docx")
    (root / "report.docx").write_text("x")
    assert wf.unique_path(root, "report.docx").name == "report(2).docx"


def test_make_and_read_back_ppt_and_word(tmp_path):
    p = make_pptx(PPT, tmp_path / "a.pptx")
    d = make_docx({"title": "Report", "sections": [{"heading": "Background", "paragraphs": ["First paragraph"], "bullets": ["Alpha"]}]},
                  tmp_path / "b.docx")
    assert "Led by a leader" in wf.read_text(p) and "First paragraph" in wf.read_text(d)
    assert wf.read_text(tmp_path / "nothing.exe") == ""


def test_file_segment_shows_name_and_content():
    assert segments_to_text([Segment("file", {"name": "report.docx"})]) == "[file: report.docx]"
    assert segments_to_text([Segment("file", {"name": "a.txt", "desc": "hello"})]) == "[file: a.txt, starts with: hello]"


async def test_received_file_is_saved_in_the_workspace_and_read(db, clock, tmp_path):
    raw = make_docx({"title": "Assignment requirements", "sections": [{"heading": "", "paragraphs": ["Write a report about dolphins"]}]},
                    tmp_path / "src.docx").read_bytes()
    svc, _, _ = make(db, clock, tmp_path, wire=Wire(raw))
    got = await svc.receive_file(friend("here you go"), {"name": "../requirements.docx", "file_id": "f1", "size": len(raw)})
    path, excerpt = got
    assert wf.inside(path, tmp_path / "server") and "Write a report about dolphins" in excerpt
    assert Path(path + ".txt").exists()
    assert await svc.receive_file(friend("x"), {"name": "virus.exe", "file_id": "f2"}) is None  # unsupported file type


# ------------------------------------------------------------------ during chat: whether to take work
async def test_plain_chat_costs_nothing(db, clock, tmp_path):
    svc, brain, _ = make(db, clock, tmp_path)
    assert await svc.consider(friend("what did you eat today"), []) == ""
    assert brain.calls == []


async def test_request_is_accepted_and_done_then_file_sent_and_he_gets_a_bit_tired(db, clock, tmp_path):
    wire, feel = Wire(), Feel()
    svc, brain, mouth = make(db, clock, tmp_path, wire=wire, feel=feel)
    note = await svc.consider(friend("can you help me make this ppt about dolphin habits"), [])
    assert "You agreed to" in note and "are starting" in note
    assert await svc.tick() == 1
    assert brain.calls == ["intent", "write"]
    (chat, path), = wire.sent
    assert path.endswith(".pptx") and wf.inside(path, tmp_path / "server") and Path(path).exists()
    assert feel.efforts == [0.03] and any("done" in s for s in mouth.said)
    task = (await WorkRepo(db).by_status("done"))[0]
    assert task.step == "sent" and task.fatigue_done


async def test_unsure_asks_first_then_the_answer_decides(db, clock, tmp_path):
    brain = Brain(intent={"work": True, "kind": "doc", "tier": "unsure", "title": "Report", "brief": "Write a course report"})
    svc, _, _ = make(db, clock, tmp_path, brain=brain)
    note = await svc.consider(friend("I have a report to write"), [])
    assert "is this important" in note
    assert [t.status for t in await WorkRepo(db).by_status("asking")] == ["asking"]
    brain.intent = {"work": True, "kind": "doc", "tier": "full", "title": "Report", "brief": "write it carefully"}
    note = await svc.consider(friend("pretty important, please write it carefully", 2), [])
    assert "extra care" in note
    t, = await WorkRepo(db).by_status("queued")
    assert t.tier == "full" and "Write a course report" in t.brief and not await WorkRepo(db).by_status("asking")


async def test_others_have_a_daily_limit_and_get_a_polite_excuse_but_owner_does_not(db, clock, tmp_path):
    brain = Brain(intent={"work": True, "kind": "doc", "tier": "full", "title": "Report", "brief": "write it as well as possible"})
    svc, _, _ = make(db, clock, tmp_path, brain=brain)
    assert "agreed" in await svc.consider(friend("help me write a report, make it as good as you can"), [])
    excuse = await svc.consider(friend("help me write another report, make it as good as you can", 2), [])
    assert "Turn it down" in excuse and "do not mention counts or limits" in excuse
    assert len(await WorkRepo(db).by_status("queued")) == 1
    for i in range(3):  # no limit for the owner
        assert "agreed" in await svc.consider(private_msg("help me write a report, do your best", msg_id=f"o{i}", sender=OWNER), [])
    clock.advance(days=1)  # quota resets the next day
    assert "agreed" in await svc.consider(friend("help me write a report, make it as good as you can", 3), [])


async def test_busy_or_tired_he_says_later_and_does_it_when_free(db, clock, tmp_path):
    life, feel = Life("helping a neighbor fix a computer"), Feel()
    svc, brain, _ = make(db, clock, tmp_path, life=life, feel=feel)
    note = await svc.consider(friend("help me make a ppt"), [])
    assert "helping a neighbor fix a computer" in note and "when you are free" in note
    assert await svc.tick() == 0 and brain.calls == ["intent"]
    life.why, feel.energy = "", 0.1  # free now, but too tired
    assert await svc.tick() == 0
    feel.energy = 0.8
    assert await svc.tick() == 1


async def test_never_free_it_is_dropped_and_he_says_so(db, clock, tmp_path):
    svc, _, mouth = make(db, clock, tmp_path, life=Life("fell asleep"))
    await svc.consider(friend("help me make a ppt"), [])
    clock.advance(hours=21)
    await svc.tick()
    assert [t.status for t in await WorkRepo(db).by_status("dropped")] == ["dropped"]
    assert any("never got around to it" in s for s in mouth.said)


# ------------------------------------------------------------------ resume after interruption
async def test_restart_resumes_from_where_it_stopped_without_rewriting(db, clock, tmp_path):
    svc, brain, _ = make(db, clock, tmp_path)
    await svc.consider(friend("help me make a ppt"), [])
    t, = await WorkRepo(db).by_status("queued")
    wd = tmp_path / "server" / "Old task"
    wd.mkdir(parents=True)
    (wd / "content.json").write_text(json.dumps(PPT, ensure_ascii=False), encoding="utf-8")
    await WorkRepo(db).update(t.id, clock.utcnow(), status="running", step="written", workdir=str(wd))
    wire = Wire()
    svc2, brain2, _ = make(db, clock, tmp_path, wire=wire)  # "restart": new service instance
    assert await svc2.tick() == 1
    assert brain2.calls == []  # content already written: no more model calls
    assert wire.sent and Path(wire.sent[0][1]).parent == wd


async def test_send_failure_retries_then_gives_up_with_an_apology(db, clock, tmp_path):
    wire = Wire(ok=False)
    svc, brain, mouth = make(db, clock, tmp_path, wire=wire, max_attempts=2)
    await svc.consider(friend("help me make a ppt"), [])
    assert await svc.tick() == 0
    assert (await WorkRepo(db).by_status("queued"))[0].step == "rendered"  # file already built, only sending left
    assert await svc.tick() == 0
    assert [t.status for t in await WorkRepo(db).by_status("failed")] == ["failed"]
    assert brain.calls.count("write") == 1 and any("did not work out" in s for s in mouth.said)


async def test_bad_content_from_the_model_is_retried(db, clock, tmp_path):
    brain = Brain(spec={"title": "", "slides": []})
    svc, _, _ = make(db, clock, tmp_path, brain=brain)
    await svc.consider(friend("help me make a ppt"), [])
    assert await svc.tick() == 0
    t, = await WorkRepo(db).by_status("queued")
    assert t.attempts == 1 and not t.step
    brain.spec = PPT
    assert await svc.tick() == 1


async def test_files_sent_earlier_are_used_in_the_task(db, clock, tmp_path):
    raw = make_docx({"title": "Requirements", "sections": [{"heading": "", "paragraphs": ["Must be at least 3000 words"]}]},
                    tmp_path / "src.docx").read_bytes()
    brain = Brain(intent={"work": True, "kind": "doc", "tier": "normal", "title": "Report", "brief": "Write according to the file",
                          "use_files": True})
    brain.spec = {"title": "Report", "sections": [{"heading": "Section 1", "paragraphs": ["Body text"]}]}
    svc, _, _ = make(db, clock, tmp_path, brain=brain, wire=Wire(raw))
    await svc.receive_file(friend("here you go"), {"name": "requirements.docx", "file_id": "f1"})
    await svc.consider(friend("help me write a report based on this"), [])
    t, = await WorkRepo(db).by_status("queued")
    assert len(t.files) == 1
    seen = []
    orig = brain.complete

    async def spy(**kw):
        seen.append(kw["messages"][-1].content)
        return await orig(**kw)

    brain.complete = spy
    await svc.tick()
    assert any("Must be at least 3000 words" in s for s in seen)


# ------------------------------------------------------------------ chat integration
class StubWork:
    def __init__(self):
        self.considered = 0

    async def consider(self, msg, history):
        self.considered += 1
        return "[Work] You agreed to make “Dolphin PPT” for Robin (casual) and are starting now."

    async def receive_file(self, msg, data):
        return ("data/workspace/received/x/requirements.docx", "Must be at least 3000 words")


async def test_work_note_and_file_content_reach_the_reply_prompt(db, clock, transport):
    import random

    from aichar.character import PromptBuilder
    from aichar.conversation import ConversationService
    from aichar.core.config import ConversationConfig
    from aichar.event_bus import EventBus
    from aichar.storage import MessageRepo, StateRepo

    from .conftest import FakeProvider, make_router, ok
    from .test_humanlike import PERSONA

    provider, work, bus = FakeProvider([ok("sure, on it")]), StubWork(), EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
                        rng=random.Random(0), state=StateRepo(db), work=work)
    msg = private_msg("help me make a ppt based on this")
    msg = msg.__class__(**{**{f: getattr(msg, f) for f in msg.__dataclass_fields__},
                           "segments": (Segment.text("help me make a ppt based on this"),
                                        Segment("file", {"name": "requirements.docx", "file_id": "f1"}))})
    await bus.publish(msg)
    prompt = provider.calls[0]["messages"][-1].content
    assert "[Work] You agreed to make “Dolphin PPT” for Robin" in prompt and "[file: requirements.docx, starts with: Must be at least 3000 words]" in prompt
    assert work.considered == 1 and [m.text for m in transport.sent] == ["sure, on it"]
    stored = await MessageRepo(db).recent(msg.chat, 5)
    assert "starts with: Must be at least 3000 words" in stored[0].text  # written back to chat history


async def test_when_both_tiers_are_used_up_no_model_is_called_for_that_person(db, clock, tmp_path):
    brain = Brain()
    svc, _, _ = make(db, clock, tmp_path, brain=brain, normal_per_day=1, full_per_day=0)
    assert "agreed" in await svc.consider(friend("help me make a ppt"), [])
    calls = len(brain.calls)
    note = await svc.consider(friend("help me make another ppt", 2), [])
    assert "Turn it down" in note and "if it is just chatting, chat as usual" in note
    assert len(brain.calls) == calls  # model not called again
    assert "agreed" in await svc.consider(private_msg("help me make a ppt", msg_id="o1", sender=OWNER), [])  # owner unaffected


# ------------------------------------------------------------------ drawing (at most 5 per day across everyone)
class ImageWire(Wire):
    def __init__(self):
        super().__init__()
        self.images: list[str] = []

    async def send_image(self, chat, path):
        self.images.append(path)
        return True


def drawing_brain():
    return Brain(intent={"work": True, "kind": "image", "tier": "normal", "title": "Cat in the rain", "brief": "Draw a cat on a windowsill on a rainy day"},
                 spec={"title": "Cat in the rain", "prompt": "An orange cat resting on a windowsill on a rainy day"})


def make_drawer(drawn):
    async def draw(prompt):
        drawn.append(prompt)
        return b"\x89PNG fake"
    return draw


async def test_drawing_is_sent_as_an_image(db, clock, tmp_path):
    from aichar.storage import LLMCallRepo  # noqa: F401
    wire, drawn = ImageWire(), []
    svc, brain, mouth = make(db, clock, tmp_path, brain=drawing_brain(), wire=wire)
    svc._drawer = make_drawer(drawn)
    note = await svc.consider(friend("draw a cat for me"), [])
    assert "draw “Cat in the rain”" in note and "will be sent when it is done" in note
    assert await svc.tick() == 1
    assert drawn == ["An orange cat resting on a windowsill on a rainy day"]
    assert len(wire.images) == 1 and wire.images[0].endswith(".png") and wf.inside(wire.images[0], tmp_path / "server")
    assert wire.sent == [] and any("done" in s for s in mouth.said)


async def test_at_most_n_drawings_a_day_for_everyone_together(db, clock, tmp_path):
    svc, _, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire(), image_per_day=2, normal_per_day=10)
    assert "agreed" in await svc.consider(friend("draw me a cat", 1, sender="2001"), [])
    # owner requests bypass the limit and do not count toward others' quota
    for i in range(3):
        assert "agreed" in await svc.consider(private_msg("draw me a cat", msg_id=f"o{i}", sender=OWNER), [])
    assert "agreed" in await svc.consider(friend("draw me a cat", 2, sender="2002"), [])
    third = await svc.consider(friend("draw me a cat", 3, sender="2003"), [])
    assert "already drew several things today" in third and "do not mention counts or limits" in third
    assert "agreed" in await svc.consider(private_msg("draw me a cat", msg_id="o9", sender=OWNER), [])  # owner can still request even when the quota is full
    clock.advance(days=1)
    assert "agreed" in await svc.consider(friend("draw me a cat", 4, sender="2003"), [])


async def test_owner_draw_orders_have_no_daily_limit_and_photos_are_taken(db, clock, tmp_path):
    svc, _, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire(), share_draw_per_day=1)
    chat = private_msg("x", sender=OWNER).chat
    for _ in range(3):  # owner must explicitly ask to draw another one (again) for the same subject; skip if already in hand
        assert "drawing" in await svc.draw_for_owner(chat, "the maple tree by the river", again=True)
    assert "already drawing" in await svc.draw_for_owner(chat, "the maple tree by the river, sunset")
    assert "drawing" in await svc.draw_for_owner(chat, "a little kitten")
    photo = await svc.draw_for_owner(chat, "how you look right now, photo")
    assert "taking" in photo
    task = (await svc._repo.by_status("queued"))[-1]
    assert "photo" in task.brief and task.tier == "normal"
    # drawings requested by the owner do not count toward proactive drawings
    svc._rng = FixedRng(0.0)
    assert await svc.maybe_share(chat, "saw a really pretty flower today")


def test_photo_requests_count_as_drawing():
    from aichar.work.service import _WORKISH
    for s in ("take a photo and show me", "send me a selfie", "take a photo of the view outside your window", "send a photo"):
        assert _WORKISH.search(s), s


# ------------------------------------------------------------------ redrawing mistakes: a verbal promise must trigger a real redraw
def said(text):
    from types import SimpleNamespace
    return SimpleNamespace(role="assistant", text=text)


async def test_complaint_about_a_delivered_drawing_queues_a_real_redo(db, clock, tmp_path):
    wire, drawn = ImageWire(), []
    svc, brain, mouth = make(db, clock, tmp_path, brain=drawing_brain(), wire=wire, normal_per_day=1)
    svc._drawer = make_drawer(drawn)
    assert "agreed" in await svc.consider(friend("draw me", 1), [])
    assert await svc.tick() == 1
    brain.intent = {"work": True, "kind": "image", "tier": "normal", "title": "x", "brief": "x",
                    "redo": True, "fix": "draw as a girl"}
    calls = len(brain.calls)
    note = await svc.consider(friend("you drew me bald, that came out wrong", 2), [])
    assert "agree to draw it again" in note and "“Cat in the rain”" in note and len(brain.calls) == calls + 1
    # already redrawing: peer saying "sounds good" does not queue another one
    assert await svc.consider(friend("sounds good", 3), [said("sorry, let me redraw it")]) == ""
    assert await svc.tick() == 1
    assert len(drawn) == 2 and len(wire.images) == 2
    # the redo task puts the requested change first and keeps the original brief; first redo does not use the peer's daily quota (set to 1 here)
    redo = (await svc._repo.by_status("done"))[-1]
    assert redo.brief.startswith("[Redo]") and "draw as a girl" in redo.brief and "Draw a cat on a windowsill on a rainy day" in redo.brief


async def test_ok_after_he_promised_a_redo_also_counts(db, clock, tmp_path):
    svc, brain, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire())
    svc._drawer = make_drawer([])
    await svc.consider(friend("draw me", 1), [])
    await svc.tick()
    brain.intent = {"work": False, "redo": False}
    assert await svc.consider(friend("you drew me bald, that came out wrong", 2), []) == ""  # model missed it this time
    brain.intent = {"work": True, "redo": True, "fix": "draw as a girl"}
    assert "agree to draw it again" in await svc.consider(friend("sounds good", 3), [said("sorry, let me redraw it")])


async def test_unrelated_chat_after_delivery_costs_nothing(db, clock, tmp_path):
    svc, brain, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire())
    svc._drawer = make_drawer([])
    await svc.consider(friend("draw me", 1), [])
    await svc.tick()
    calls = len(brain.calls)
    assert await svc.consider(friend("thanks, looks great", 2), [said("done")]) == ""
    assert len(brain.calls) == calls  # no complaint: do not call model
    clock.advance(hours=4)  # too much time passed: not feedback on that picture, treat as a normal request
    brain.intent = {"work": True, "kind": "image", "tier": "normal", "title": "New drawing", "brief": "b", "redo": True}
    note = await svc.consider(friend("draw me please, the last one was bald", 3), [])
    assert "again" not in note and "“New drawing”" in note


# ------------------------------------------------------------------ proactively drawing things it saw for the owner
class FixedRng:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


async def test_he_sometimes_draws_what_he_saw_for_owner_only_and_it_does_not_count(db, clock, tmp_path):
    wire, drawn = ImageWire(), []
    svc, brain, mouth = make(db, clock, tmp_path, brain=drawing_brain(), wire=wire, image_per_day=1,
                             share_draw_per_day=2)
    svc._drawer, svc._rng = make_drawer(drawn), FixedRng(0.0)
    owner_chat = private_msg("x", sender=OWNER).chat
    assert await svc.maybe_share(owner_chat, "yeah, just walked by the river\nsaw a really beautiful flower in full bloom")
    assert not await svc.maybe_share(friend("x").chat, "saw a really pretty flower today")  # other peers: do not draw proactively
    assert not await svc.maybe_share(owner_chat, "sketched that flower real quick")  # already talks about drawing: do not draw again
    assert not await svc.maybe_share(owner_chat, "so tired today")  # does not mention seeing anything
    assert await svc.tick() == 1
    assert len(wire.images) == 1 and any("drew it on a whim" in s for s in mouth.said)
    # does not count toward the daily limit of 5 (set to 1 here): others can still ask for drawings
    assert "agreed" in await svc.consider(friend("draw me a cat"), [])
    # proactive drawings also have a daily limit
    assert await svc.maybe_share(owner_chat, "saw such a cute cat")
    assert not await svc.maybe_share(owner_chat, "saw another gorgeous sunset")


async def test_other_people_seeing_or_just_so_is_not_something_he_saw(db, clock, tmp_path):
    """"you happened to see" is not the character seeing something pretty, so it should not trigger drawing."""
    svc, _, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire())
    svc._rng = FixedRng(0.0)
    chat = private_msg("x", sender=OWNER).chat
    for s in ("I was sleepy earlier and unsent it to reply later, didn't expect you just saw it", "you saw that message, right", "you noticed it, kinda embarrassing",
              "just saw your message"):
        assert not await svc.maybe_share(chat, s), s
    assert await svc.maybe_share(chat, "after you left, I saw such a cute cat")


async def test_drawing_what_he_saw_is_left_to_chance(db, clock, tmp_path):
    svc, _, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire())
    svc._rng = FixedRng(0.99)
    assert not await svc.maybe_share(private_msg("x", sender=OWNER).chat, "saw a pretty flower")


async def test_every_sent_reply_is_offered_for_drawing(db, clock, transport):
    import random

    from aichar.character import PromptBuilder
    from aichar.conversation import ConversationService
    from aichar.core.config import ConversationConfig
    from aichar.event_bus import EventBus
    from aichar.storage import MessageRepo, StateRepo

    from .conftest import FakeProvider, make_router, ok
    from .test_humanlike import PERSONA

    class Spy(StubWork):
        def __init__(self):
            super().__init__()
            self.shared = []

        async def consider(self, msg, history):
            return ""

        async def maybe_share(self, chat, text):
            self.shared.append((chat.key, text))
            return False

    provider, work, bus = FakeProvider([ok("just walked by the river, saw a pretty flower")]), Spy(), EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
                        rng=random.Random(0), state=StateRepo(db), work=work)
    m = private_msg("what are you doing", sender=OWNER)
    await bus.publish(m)
    assert work.shared == [(m.chat.key, "just walked by the river, saw a pretty flower")]


# ------------------------------------------------------------------ reading text files works even when work tasks are disabled
async def test_reading_files_works_while_work_is_off(db, clock, tmp_path):
    raw = make_docx({"title": "Requirements", "sections": [{"heading": "", "paragraphs": ["due Friday"]}]},
                    tmp_path / "src.docx").read_bytes()
    svc, brain, _ = make(db, clock, tmp_path, wire=Wire(raw))
    svc._cfg = svc._cfg.model_copy(update={"enabled": False, "read_files": True})
    got = await svc.receive_file(friend("here you go"), {"name": "requirements.docx", "file_id": "f1"})
    assert got and "due Friday" in got[1]
    assert await svc.consider(friend("help me make a ppt"), []) == "" and brain.calls == []  # work tasks disabled: do not take work
    assert not await svc.maybe_share(private_msg("x", sender=OWNER).chat, "saw a pretty flower")
    svc._cfg = svc._cfg.model_copy(update={"read_files": False})
    assert await svc.receive_file(friend("here you go"), {"name": "requirements.docx", "file_id": "f1"}) is None


# ------------------------------------------------------------------ character offers to draw and peer accepts: actually draw
async def test_yes_to_his_own_offer_to_draw_is_a_real_request(db, clock, tmp_path):
    svc, brain, _ = make(db, clock, tmp_path, brain=drawing_brain(), wire=ImageWire())
    offer = said("just saw this\nI can't make those instant pics, could draw an orange cat by hand though, want one?")
    assert "agreed" in await svc.consider(friend("sure", 1), [offer])
    assert len(await svc._repo.by_status("queued")) == 1
    # character did not offer to draw, peer casually says "sure": do not call model
    calls = len(brain.calls)
    assert await svc.consider(friend("sure", 2, sender="2002"), [said("noodles for lunch today?")]) == ""
    assert len(brain.calls) == calls


def test_draw_promise_catches_promises_but_not_his_own_daily_drawing():
    from aichar.conversation.style import draw_promise
    for s in ("ok I'll go draw it\nhold on", "I'll draw it right now", "let me draw one for you", "I'll send you the drawing once it's done", "hold on, the drawing is almost done"):
        assert draw_promise(s), s
    for s in ("spent today painting a sign", "I can't make those instant pics, could draw an orange cat by hand though, want one?", "my drawing turned out okay", "you draw so well"):
        assert not draw_promise(s), s


async def test_promise_to_draw_without_a_task_is_rewritten(db, clock, transport):
    import random

    from aichar.character import PromptBuilder
    from aichar.conversation import ConversationService
    from aichar.core.config import ConversationConfig
    from aichar.event_bus import EventBus
    from aichar.storage import MessageRepo, StateRepo

    from .conftest import FakeProvider, make_router, ok
    from .test_humanlike import PERSONA

    class NoWork(StubWork):
        async def consider(self, msg, history):
            self.considered += 1
            return ""

        async def has_open(self, chat, requester_id):
            return False

    provider, bus = FakeProvider([ok("ok I'll go draw it\nhold on"), ok("what kind of orange cat do you want")]), EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
                        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
                        rng=random.Random(0), state=StateRepo(db), work=NoWork())
    await bus.publish(private_msg("sure", sender="2001"))
    assert "[Rewrite]" in provider.calls[1]["messages"][-1].content
    assert [m.text for m in transport.sent] == ["what kind of orange cat do you want"]


def test_same_drawing_match():
    """A queued "snowy mountain" and a newly written "a snowy mountain, wide shot..." count as the same drawing; different subjects do not."""
    from aichar.work.service import _same_drawing
    assert _same_drawing("snowy mountain", "a snowy mountain, wide composition, rocky slopes from the base to the middle")
    assert _same_drawing("a snowy mountain", "snowy mountain")
    assert not _same_drawing("snowy mountain", "a little kitten")
    assert not _same_drawing("a", "snowy mountain")  # too short to count
