"""Preview of a group chat: when does the character speak up in a group it may watch and interject in, and when not?

Uses a temporary database and a fake clock: your real data is not touched and nothing is sent to anyone.
Usage, in the project root:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe scripts\\preview_group.py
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
from aichar.core.config import GroupPermission, load_settings
from aichar.core.events import ChatRef, InboundMessage, OutboundMessage, Segment
from aichar.emotion import EmotionService
from aichar.event_bus import EventBus
from aichar.llm_router import build_router
from aichar.storage import Database, LLMCallRepo, MessageRepo

sys.stdout.reconfigure(encoding="utf-8")
GROUP = "900001"

# (minutes since the previous message, who, what they say, is the character mentioned)   who: owner, or a group member's name
SCRIPT = [
    (0, "Robin", "lunch at the cafeteria was awful today", False),
    (1, "Sam", "my takeout was a disaster too", False),
    (1, "owner", "I made an omelette myself, it was okay", False),
    (2, "Robin", "Finn what do you usually eat", False),
    (3, "Sam", "anyone up for a game?", False),
    (12, "owner", "anyone want to go hiking this weekend?", False),
    (1, "Robin", "@Finn are you coming?", True),
]


class PrintTransport:
    name = "console"

    def __init__(self) -> None:
        self.count = 0

    async def send(self, message: OutboundMessage) -> None:
        self.count += 1
        print(f"        {fill('$ME')}: {message.text}")

    def run(self, on_start, on_stop) -> None:
        raise NotImplementedError


async def main() -> None:
    s = load_settings()
    s.owner_ids.setdefault("console", "owner")  # the owner in this preview
    tmp = Path(tempfile.mkdtemp(prefix="aichar-preview-"))
    clock = FakeClock(datetime(2026, 11, 16, 12, 30, tzinfo=ZoneInfo(s.timezone)), s.timezone)
    db = Database(f"sqlite+aiosqlite:///{(tmp / 'main.db').as_posix()}")
    await db.migrate()
    router = build_router(s.llm, LLMCallRepo(db), clock)
    persona = load_persona(s.persona_file)
    set_terms(me=persona.name, owner=persona.owner_title, who=persona.identity)
    emotion = EmotionService(db_path=str(tmp / "emotion.db"), clock=clock, owner_ids=dict(s.owner_ids),
                             owner_name=persona.owner_title or "Owner", router=router, mode="on")
    bus = EventBus()
    conf = s.conversation.model_copy(update={"turn_log_dir": "",
        "reply_delay_min_s": 0, "reply_delay_max_s": 0, "typing_chars_per_s": 0, "read_chars_per_s": 0, "slow_start_chance": 0,
        "groups": {GROUP: GroupPermission(watch=True, interject=True)},
    })
    transport = PrintTransport()
    ConversationService(
        bus=bus, transport=transport, router=router, messages=MessageRepo(db),
        prompts=PromptBuilder(persona, conf.max_reply_chars, dict(s.owner_ids)), clock=clock, config=conf,
        advisor=emotion,
    )
    owner = s.owner_ids.get("console", "owner")
    ids = {"Robin": "20001", "Sam": "20002"}
    chat = ChatRef("console", "group", GROUP)
    print(f"Group permissions: watch + interject. Cooldown {conf.interject_cooldown_s:.0f} s, at most {conf.interject_max_per_day} a day.\n")
    try:
        for i, (gap, who, text, at) in enumerate(SCRIPT, 1):
            clock.advance(minutes=gap)
            name = (persona.owner_title or "Owner") if who == "owner" else who
            before = transport.count
            print(f"[{clock.now():%H:%M}] {name}: {text}")
            await bus.publish(InboundMessage(
                chat=chat, sender_id=owner if who == "owner" else ids[who], sender_name="" if who == "owner" else who,
                segments=(Segment.text(text),), mentioned_me=at, platform_msg_id=f"g{i}", sent_at=clock.now(),
            ))
            if transport.count == before:
                print("        (says nothing)")
        u = await LLMCallRepo(db).summary()
        print(f"\n{len(SCRIPT)} group messages, {u.calls} model calls, {u.prompt_tokens} tokens in, {u.completion_tokens} tokens out")
    finally:
        emotion.close()
        await router.aclose()
        await db.close()


asyncio.run(main())
