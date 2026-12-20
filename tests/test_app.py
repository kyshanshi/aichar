"""Integration test: the real wiring with a fake transport and a fake model, through the whole chain, and the chat must still be there after a restart."""
from pathlib import Path

from aichar.app import build_app
from aichar.core.config import Settings
from aichar.core.events import TransportStatus
from aichar.llm_router import LLMRouter
from aichar.storage import LLMCallRepo, MessageRepo

from .conftest import FakeProvider, FakeTransport, llm_config, ok, private_msg

ROOT = Path(__file__).resolve().parents[1]


def settings(tmp_path) -> Settings:
    return Settings.model_validate({
        "database_url": f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}",
        "persona_file": str(ROOT / "config" / "persona.example.yaml"),
        "transport": {"kind": "console"},
        "conversation": {"reply_delay_min_s": 0, "reply_delay_max_s": 0},
    })


def make(tmp_path, clock, provider):
    s = settings(tmp_path)
    transport = FakeTransport()
    app = build_app(s, clock=clock, transport=transport)
    # The router uses the fake model; everything else is wired up for real
    app.conversation._router = LLMRouter(
        config=llm_config(), providers={"p": provider}, calls=LLMCallRepo(app.db), clock=clock
    )
    return app, transport


async def test_end_to_end_and_restart_keeps_conversation(tmp_path, clock):
    p1 = FakeProvider([ok("got it, Robin")])
    app, transport = make(tmp_path, clock, p1)
    await app.start()
    await app.bus.publish(TransportStatus("fake", True))
    await app.bus.publish(private_msg("my name is Robin", msg_id="1"))
    assert [m.text for m in transport.sent] == ["got it, Robin"]
    await app.stop()

    # "Restart": fresh process state, same database file
    p2 = FakeProvider([ok("you're Robin")])
    app2, transport2 = make(tmp_path, clock, p2)
    await app2.start()
    await app2.bus.publish(TransportStatus("fake", True))
    await app2.bus.publish(private_msg("what's my name", msg_id="2"))
    assert [m.text for m in transport2.sent] == ["you're Robin"]
    seen = [(m.role, m.content) for m in p2.calls[0]["messages"][1:]]
    assert seen[:2] == [("user", "my name is Robin"), ("assistant", "got it, Robin")]
    assert seen[2][0] == "user" and seen[2][1].startswith("what's my name\n\n[Current situation]")
    assert len(await MessageRepo(app2.db).recent(private_msg("x").chat, 10)) == 4
    await app2.stop()


async def test_online_backfills_and_replies_before_life_starts(tmp_path, clock):
    """Once connected, first fetch messages missed while offline, answer them, and only then start the daily rhythm (writing to people first)."""
    import asyncio
    s = settings(tmp_path)
    s = s.model_copy(update={"emotion": s.emotion.model_copy(update={"mode": "on", "db_path": str(tmp_path / "e.db")}),
                             "life": s.life.model_copy(update={"enabled": True, "daily_plan": False, "growth": False,
                                                               "diary": False})})
    app = build_app(s, clock=clock, transport=FakeTransport())
    assert app.life is not None
    order: list[str] = []

    async def slow_backfill():
        await asyncio.sleep(0.05)  # fetching takes time
        order.append("fetch")
        return 3

    async def catch_up():
        order.append("reply")
        return 1

    async def life_start():
        order.append("daily rhythm")

    await app.start()
    app.conversation.backfill, app.conversation.catch_up, app.life.start = slow_backfill, catch_up, life_start
    await app.bus.publish(TransportStatus("fake", True))
    for _ in range(100):
        if "daily rhythm" in order:
            break
        await asyncio.sleep(0.01)
    await app.stop()
    # The conversation service itself looks for unanswered messages every 10 minutes (and once at the start, before the missed ones are in), so there may be an extra "reply" at the beginning;
    # what has to hold: fetch, then the replies to what was fetched, and only then the daily rhythm
    i = order.index("fetch")
    assert order[i:] == ["fetch", "reply", "daily rhythm"]




def test_secrets_are_not_in_repo_files():
    """The example settings must not contain real secrets, and no key may be hard-coded."""
    import re

    pat = re.compile(r"sk-[A-Za-z0-9]{16,}")
    hits = []
    for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "config").glob("*.example.yaml")) + [ROOT / ".env.example"]:
        if pat.search(p.read_text(encoding="utf-8")):
            hits.append(str(p))
    assert hits == []
