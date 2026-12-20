"""Preview of long-term memory: does the character still remember things days later, after much other talk?

For the demonstration, memories are formed after 8 messages and only the last 4 messages are in context, far fewer than normal.

Uses a temporary database and a fake clock: your real data is not touched and nothing is sent to anyone.
Usage, in the project root:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe scripts\\preview_memory.py
"""
import asyncio
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from aichar.character import PromptBuilder, load_persona
from aichar.core.terms import fill, set_terms
from aichar.conversation import ConversationService
from aichar.core.clock import FakeClock
from aichar.core.config import load_settings
from aichar.core.events import ChatRef, InboundMessage, OutboundMessage, Segment
from aichar.event_bus import EventBus
from aichar.llm_router import build_router
from aichar.memory import MemoryService
from aichar.storage import Database, LLMCallRepo, MemoryRepo, MessageRepo, StateRepo

sys.stdout.reconfigure(encoding="utf-8")

# (minutes since the previous message, what the owner says)
DAY1 = [
    (0, "guess what, I have to go to Lisbon for work next month, for a week"),
    (1, "leaving around the 12th"),
    (2, "oh and I'm learning to cook. made an omelette yesterday, way too salty"),
    (3, "do you like spicy food?"),
    (2, "I can't eat spicy food at all"),
    (5, "so tired today, off to bed"),
]
LATER = [
    (60 * 24 * 4, "you there?"),
    (1, "where did I say I'm going for work again?"),
    (2, "curry tonight? what should we order"),
]


class PrintTransport:
    name = "console"

    async def send(self, message: OutboundMessage) -> None:
        print(f"    {fill('$ME')}: {message.text}")

    def run(self, on_start, on_stop) -> None:
        raise NotImplementedError


async def main() -> None:
    s = load_settings()
    s.owner_ids.setdefault("console", "owner")  # the owner in this preview
    tmp = Path(tempfile.mkdtemp(prefix="aichar-preview-"))
    clock = FakeClock(datetime(2026, 11, 16, 21, 0, tzinfo=ZoneInfo(s.timezone)), s.timezone)
    db = Database(f"sqlite+aiosqlite:///{(tmp / 'main.db').as_posix()}")
    await db.migrate()
    router = build_router(s.llm, LLMCallRepo(db), clock)
    persona = load_persona(s.persona_file)
    set_terms(me=persona.name, owner=persona.owner_title, who=persona.identity)
    mem_cfg = s.memory.model_copy(update={"enabled": True, "consolidate_every": 8, "min_batch": 4})
    memory = MemoryService(
        messages=MessageRepo(db), memories=MemoryRepo(db), state=StateRepo(db), router=router, clock=clock,
        config=mem_cfg, persona_name=persona.name, owner_ids=dict(s.owner_ids), owner_title=persona.owner_title,
        timezone=s.timezone,
    )
    original = memory.recall

    async def traced(msg, history):
        text = await original(msg, history)
        for line in text.splitlines():
            print(f"      {line}")
        return text

    memory.recall = traced  # type: ignore[method-assign]
    bus = EventBus()
    conf = s.conversation.model_copy(update={"turn_log_dir": "",
        "reply_delay_min_s": 0, "reply_delay_max_s": 0, "typing_chars_per_s": 0, "read_chars_per_s": 0, "slow_start_chance": 0, "history_turns": 4,
    })
    ConversationService(
        bus=bus, transport=PrintTransport(), router=router, messages=MessageRepo(db),
        prompts=PromptBuilder(persona, conf.max_reply_chars, dict(s.owner_ids)), clock=clock, config=conf,
        memory=memory,
    )
    owner = s.owner_ids.get("console", "owner")
    chat = ChatRef("console", "private", owner)
    n = 0

    async def say(gap_min: int, text: str) -> None:
        nonlocal n
        n += 1
        clock.advance(minutes=gap_min)
        print(f"\n[{clock.now():%m-%d %H:%M}] {persona.owner_title or 'Owner'}: {text}")
        await bus.publish(InboundMessage(
            chat=chat, sender_id=owner, sender_name="", segments=(Segment.text(text),),
            mentioned_me=True, platform_msg_id=f"p{n}", sent_at=clock.now(),
        ))

    try:
        print("=" * 12, "Day one", "=" * 12)
        for gap, text in DAY1:
            await say(gap, text)
        print("\n" + "=" * 12, "Memories formed so far", "=" * 12)
        for m in await MemoryRepo(db).list_all():
            day = m.created_at.astimezone(clock.now().tzinfo)
            print(f"  [{m.kind}, importance {m.importance:.1f}, {day:%m-%d}] {m.text}  | keywords: {m.keywords or '-'}")
        print("\n" + "=" * 12, "Four days later (only the last 4 messages are in context, day one is long gone)", "=" * 12)
        for gap, text in LATER:
            await say(gap, text)
        u = await LLMCallRepo(db).summary()
        print(f"\n{u.calls} model calls (memory included), {u.prompt_tokens} tokens in, {u.completion_tokens} tokens out")
    finally:
        await router.aclose()
        await db.close()


asyncio.run(main())
