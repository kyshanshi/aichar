import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from aichar.core.clock import FakeClock, SystemClock
from aichar.core.config import LLMConfig, Settings, load_settings
from aichar.core.events import Segment, segments_to_text
from aichar.event_bus import EventBus

ROOT = Path(__file__).resolve().parents[1]


def test_system_clock_uses_configured_timezone_not_os_timezone():
    # the computer may be set to another time zone; the character's time must follow the configured one
    now = SystemClock("America/New_York").now()
    assert now.utcoffset() in (timedelta(hours=-5), timedelta(hours=-4))
    assert SystemClock("Asia/Tokyo").now().utcoffset() == timedelta(hours=9)


async def test_fake_clock_sleep_advances_without_waiting():
    c = FakeClock(datetime(2026, 1, 1, 8, 0, tzinfo=ZoneInfo("Asia/Tokyo")), "Asia/Tokyo")
    await c.sleep(3600)
    assert c.now().hour == 9 and c.slept == [3600]
    assert c.utcnow().tzinfo == timezone.utc and c.utcnow().hour == 0


def test_fake_clock_rejects_naive_datetime():
    with pytest.raises(ValueError):
        FakeClock(datetime(2026, 1, 1))


def test_segments_to_text_uses_placeholders():
    segs = [Segment("mention", {"name": "Finn"}), Segment.text("look at this"), Segment("image"), Segment("weird")]
    assert segments_to_text(segs) == "@Finn look at this[image][unsupported message]"


def test_stickers_shares_and_quotes_are_readable():
    segs = [Segment.text("haha"), Segment("face", {"name": "smirk"}), Segment("sticker", {"name": "hehe"}), Segment("face")]
    assert segments_to_text(segs) == "haha[sticker: smirk][sticker: hehe][sticker]"
    share = Segment("share", {"app": "videos", "title": "Kittens fight over a box", "desc": "", "url": "https://example.com/v/1"})
    assert segments_to_text([share]) == "[shared (videos): Kittens fight over a box https://example.com/v/1]"
    assert segments_to_text([Segment("share", {"app": "", "title": "", "desc": "", "url": ""})]) == "[shared link]"
    quote = Segment("reply", {"message_id": "1"})
    assert segments_to_text([quote, Segment.text("mm")]) == "[quoted a message] mm"
    quote = Segment("reply", {"who": "Robin", "text": "see you tomorrow"})
    assert segments_to_text([quote, Segment.text("ok")]) == "[quoting Robin: see you tomorrow] ok"


class A:
    pass


class B:
    pass


async def test_bus_routes_by_type_and_isolates_failures(caplog):
    bus = EventBus()
    got: list[str] = []

    async def good(e):
        got.append("good")

    async def bad(e):
        raise RuntimeError("boom")

    async def other(e):
        got.append("other")

    bus.subscribe(A, bad)
    bus.subscribe(A, good)
    bus.subscribe(B, other)
    await bus.publish(A())  # an error in bad must not affect good and must not reach the publisher
    assert got == ["good"]
    assert bus.handler_errors == 1
    assert "Event handler failed" in caplog.text


async def test_bus_publish_nowait_and_drain():
    bus = EventBus()
    done: list[int] = []

    async def slow(e):
        await asyncio.sleep(0.01)
        done.append(1)

    bus.subscribe(A, slow)
    bus.publish_nowait(A())
    assert done == []
    await bus.drain()
    assert done == [1]


def test_example_configs_are_valid(tmp_path, monkeypatch):
    s = load_settings(ROOT / "config" / "settings.example.yaml", env_file=None)
    assert s.transport.kind == "console"
    assert s.llm.routes["chat_reply"].models and all(m in s.llm.models for r in s.llm.routes.values() for m in r.models)
    from aichar.character import load_persona

    assert load_persona(ROOT / "config" / "persona.example.yaml").name


def test_config_rejects_dangling_references():
    with pytest.raises(ValueError, match="not defined|unknown|does not exist"):
        LLMConfig.model_validate(
            {"providers": {}, "models": {}, "routes": {"chat_reply": {"models": ["nope"]}}}
        )
    with pytest.raises(ValueError):
        Settings.model_validate({"conversation": {"reply_delay_min_s": 5, "reply_delay_max_s": 1}})


def test_missing_config_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="settings.example.yaml"):
        load_settings(tmp_path / "nope.yaml", env_file=None)


async def test_extra_body_reaches_the_request():
    """Extra request parameters from the model settings end up in the request."""
    import json as _json

    import httpx

    from aichar.llm_router import ChatMessage
    from aichar.llm_router.provider import OpenAICompatProvider

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(_json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "here"}}], "usage": {}})

    p = OpenAICompatProvider(base_url="http://x/v1", api_key="k", http_transport=httpx.MockTransport(handler))
    await p.complete(model="some-model", messages=[ChatMessage("user", "you there?")], max_tokens=10, temperature=0.8,
                     timeout_s=5, extra={"thinking": {"type": "enabled"}, "reasoning_effort": "low"})
    assert seen["thinking"] == {"type": "enabled"} and seen["reasoning_effort"] == "low" and seen["model"] == "some-model"
    await p.aclose()


async def test_drain_returns_when_a_task_has_only_just_finished():
    """This used to spin forever, which could hang the program on /quit."""
    bus = EventBus()
    bus.publish_nowait(object())
    await asyncio.sleep(0)  # the task is done now, but not removed yet
    assert len(bus._tasks) == 1
    await bus.drain()
    assert not bus._tasks
