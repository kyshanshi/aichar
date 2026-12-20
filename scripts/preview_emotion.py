"""Preview of the emotion engine: a real model plays a chat with the owner while time moves on, to see how state and replies change.

Uses a temporary database and a fake clock: your real data is not touched and nothing is sent to anyone.
Usage, in the project root:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe scripts\\preview_emotion.py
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
from aichar.emotion import EmotionService
from aichar.event_bus import EventBus
from aichar.llm_router import build_router
from aichar.storage import Database, LLMCallRepo, MessageRepo

sys.stdout.reconfigure(encoding="utf-8")

# (minutes since the previous message, what the owner says)
SCRIPT = [
    (0, "you there?"),
    (1, "the notes you sorted yesterday are a total mess"),
    (4, "what do you want for dinner"),
    (20, "sorry, I was too harsh earlier"),
    (2, "so what about dinner"),
    (180, "what are you up to"),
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
    clock = FakeClock(datetime(2026, 11, 16, 14, 0, tzinfo=ZoneInfo(s.timezone)), s.timezone)
    db = Database(f"sqlite+aiosqlite:///{(tmp / 'main.db').as_posix()}")
    await db.migrate()
    router = build_router(s.llm, LLMCallRepo(db), clock)
    router._clock = clock
    persona = load_persona(s.persona_file)
    set_terms(me=persona.name, owner=persona.owner_title, who=persona.identity)
    emotion = EmotionService(
        db_path=str(tmp / "emotion.db"), clock=clock, owner_ids=dict(s.owner_ids),
        owner_name=persona.owner_title or "Owner", router=router, mode="on",
    )
    bus = EventBus()
    conf = s.conversation.model_copy(update={"turn_log_dir": "", "reply_delay_min_s": 0, "reply_delay_max_s": 0, "typing_chars_per_s": 0, "read_chars_per_s": 0, "slow_start_chance": 0})
    builder = PromptBuilder(persona, conf.max_reply_chars, dict(s.owner_ids))
    ConversationService(
        bus=bus, transport=PrintTransport(), router=router, messages=MessageRepo(db),
        prompts=builder, clock=clock, config=conf, advisor=emotion,
    )

    # wrap assess() to print the state notes at each step
    original = emotion.assess

    async def traced(msg, **kw):
        advice = await original(msg, **kw)
        for line in advice.situation.splitlines():
            print(f"      - {line}")
        return advice

    emotion.assess = traced  # type: ignore[method-assign]

    owner = s.owner_ids.get("console", "owner")
    chat = ChatRef("console", "private", owner)
    try:
        for i, (gap_min, text) in enumerate(SCRIPT, 1):
            if gap_min:
                clock.advance(minutes=gap_min)
            print(f"\n[{clock.now():%H:%M}] {persona.owner_title or 'Owner'}: {text}")
            await bus.publish(InboundMessage(
                chat=chat, sender_id=owner, sender_name="", segments=(Segment.text(text),),
                mentioned_me=True, platform_msg_id=f"p{i}", sent_at=clock.now(),
            ))
        u = await LLMCallRepo(db).summary()
        print(f"\n{u.calls} model calls, {u.prompt_tokens} tokens in, {u.completion_tokens} tokens out")
    finally:
        emotion.close()
        await router.aclose()
        await db.close()


asyncio.run(main())
