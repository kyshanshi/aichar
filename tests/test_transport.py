"""Transport tests: sending and receiving in the terminal, and a check that the core does not depend on a particular transport."""
import ast
import io
from pathlib import Path

from aichar.core.events import ChatRef, InboundMessage, OutboundMessage, Segment, TransportStatus
from aichar.event_bus import EventBus
from aichar.transport.console import ConsoleTransport

SRC = Path(__file__).resolve().parents[1] / "src" / "aichar"
CHAT = ChatRef("console", "private", "console-user")


async def test_console_session_from_start_to_quit(clock, monkeypatch, capsys):
    """Come online, receive a line, answer, finish with /quit; blank lines are not messages."""
    bus, log = EventBus(), []
    t = ConsoleTransport(bus, clock)

    async def on_status(evt: TransportStatus) -> None:
        log.append(f"online={evt.online}")

    async def on_message(msg: InboundMessage) -> None:
        log.append(f"{msg.chat.key} {msg.text}")
        await t.send(OutboundMessage(msg.chat, (Segment.text("I'm here"),)))

    async def on_start() -> None:
        log.append("start")

    async def on_stop() -> None:
        log.append("stop")

    bus.subscribe(TransportStatus, on_status)
    bus.subscribe(InboundMessage, on_message)
    monkeypatch.setattr("sys.stdin", io.StringIO("\nyou there?\n/quit\nnever read\n"))
    await t._main(on_start, on_stop)
    assert log == ["start", "online=True", "console:private:console-user you there?", "stop"]
    assert "Finn> I'm here" in capsys.readouterr().out


async def test_console_message_ids_differ_after_a_restart(clock, monkeypatch):
    """A repeated id is taken for a duplicate, so the first messages after a restart would get no answer."""
    ids = []

    async def nothing() -> None:
        pass

    async def on_message(msg: InboundMessage) -> None:
        ids.append(msg.platform_msg_id)

    for _ in range(2):
        bus = EventBus()
        bus.subscribe(InboundMessage, on_message)
        monkeypatch.setattr("sys.stdin", io.StringIO("one\ntwo\n/quit\n"))
        await ConsoleTransport(bus, clock)._main(nothing, nothing)
    assert len(ids) == len(set(ids)) == 4


async def test_console_shows_where_files_and_pictures_are(clock, tmp_path, capsys):
    t = ConsoleTransport(EventBus(), clock)
    assert await t.send_file(CHAT, str(tmp_path / "a.docx"), "a.docx") is True
    assert await t.send_image(CHAT, str(tmp_path / "b.png")) is True
    out = capsys.readouterr().out
    assert f"[file] {(tmp_path / 'a.docx').resolve()}" in out and f"[image] {(tmp_path / 'b.png').resolve()}" in out


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_only_app_knows_which_transport_is_used():
    """Decoupling check: apart from app.py, which puts everything together, modules may only use the transport interface and never import a particular transport."""
    offenders = [
        str(p.relative_to(SRC)) for p in SRC.rglob("*.py")
        if p.name != "app.py" and p.parent != SRC / "transport" and "aichar.transport.console" in _imports(p)
    ]
    assert offenders == []
