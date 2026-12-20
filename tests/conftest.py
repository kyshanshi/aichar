"""Shared stand-ins for the tests: fake clock, fake transport, fake model, temporary database."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from aichar.core.clock import FakeClock
from aichar.core.config import LLMConfig, ModelConfig, ProviderConfig, RouteConfig
from aichar.core.terms import set_terms
from aichar.core.events import ChatRef, InboundMessage, OutboundMessage, Segment
from aichar.llm_router import ChatMessage, LLMError, LLMResult, LLMRouter
from aichar.storage import Database, LLMCallRepo
from aichar.transport.base import TransportError

TZ = ZoneInfo("UTC")


@pytest.fixture(autouse=True)
def _terms():
    """In the tests the character is called Finn and calls the owner Cap."""
    set_terms(me="Finn", owner="Cap", who="a guy in his early twenties who works in a bookshop")


class FakeTransport:
    name = "fake"

    def __init__(self) -> None:
        self.sent: list[OutboundMessage] = []
        self.fail = False

    async def send(self, message: OutboundMessage) -> None:
        if self.fail:
            raise TransportError("pretending to be offline")
        self.sent.append(message)

    def run(self, on_start, on_stop) -> None:  # not used in the tests
        raise NotImplementedError


class FakeProvider:
    """Returns results or raises errors in the order of the script; keeps returning the last entry once it runs out."""

    def __init__(self, script: list[LLMResult | LLMError]) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    async def complete(self, *, model, messages, max_tokens, temperature, timeout_s) -> LLMResult:
        self.calls.append({"model": model, "messages": list(messages), "max_tokens": max_tokens})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, LLMError):
            raise item
        return item

    async def aclose(self) -> None:
        pass


def ok(text: str = "sure", pt: int = 100, ct: int = 20) -> LLMResult:
    return LLMResult(text, pt, ct)


def llm_config(models: list[str] | None = None, retries: int = 1) -> LLMConfig:
    models = models or ["main"]
    return LLMConfig(
        providers={"p": ProviderConfig(base_url="http://x/v1", api_key_env="X")},
        models={m: ModelConfig(provider="p", model=f"{m}-id", price_in_per_mtok=2.0, price_out_per_mtok=8.0) for m in models},
        routes={"chat_reply": RouteConfig(models=models, retries=retries)},
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(datetime(2026, 11, 15, 21, 0, tzinfo=TZ))


@pytest.fixture
async def db(tmp_path):
    database = Database(f"sqlite+aiosqlite:///{(tmp_path / 't.db').as_posix()}")
    await database.migrate()
    yield database
    await database.close()


@pytest.fixture
def transport() -> FakeTransport:
    return FakeTransport()


def make_router(db: Database, clock: FakeClock, provider: FakeProvider, **cfg) -> LLMRouter:
    return LLMRouter(config=llm_config(**cfg), providers={"p": provider}, calls=LLMCallRepo(db), clock=clock)


def private_msg(text: str, msg_id: str = "1", sender: str = "1001", at: datetime | None = None) -> InboundMessage:
    return InboundMessage(
        chat=ChatRef("fake", "private", sender),
        sender_id=sender,
        sender_name="Robin",
        segments=(Segment.text(text),),
        mentioned_me=True,
        platform_msg_id=msg_id,
        sent_at=at or datetime(2026, 11, 15, 21, 0, tzinfo=TZ),
    )


def group_msg(text: str, *, mentioned: bool, msg_id: str = "1", group: str = "9001") -> InboundMessage:
    return InboundMessage(
        chat=ChatRef("fake", "group", group),
        sender_id="1002",
        sender_name="Walt",
        segments=(Segment.text(text),),
        mentioned_me=mentioned,
        platform_msg_id=msg_id,
        sent_at=datetime(2026, 11, 15, 21, 0, tzinfo=TZ),
    )
