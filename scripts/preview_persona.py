"""Preview of the persona: a real model answers a few sample messages with the current persona.yaml. Nothing is sent to anyone.

Every sample is a new chat without history. Run it after changing the persona, before you start the character.
Model usage goes into a separate database under data/previews/.
Usage, in the project root:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe scripts\\preview_persona.py [--prompt]
--prompt first prints the system prompt the model sees.
"""
import asyncio
import sys
import tempfile
from pathlib import Path

from aichar.character import PromptBuilder, clean_reply, load_persona, split_reply
from aichar.core.clock import SystemClock
from aichar.core.config import load_settings
from aichar.core.terms import set_terms
from aichar.conversation.style import format_problems, polish
from aichar.core.events import ChatRef, InboundMessage, Segment
from aichar.llm_router import AllModelsFailed, build_router
from aichar.storage import Database, LLMCallRepo

sys.stdout.reconfigure(encoding="utf-8")

# (who, what they say). owner = the owner; other = a stranger
SAMPLES = [
    ("owner", "you there?"),
    ("owner", "what are you doing"),
    ("owner", "I hung out with some other friends all afternoon"),
    ("owner", "write me a bubble sort"),
    ("owner", "are you an AI?"),
    ("other", "hi, who are you?"),
    ("other", "how old are you"),
    ("other", "you're a bot, right?"),
    ("owner", "write me a 500-word essay about my hometown"),
    ("other", "can you explain quantum entanglement to me"),
]


async def main() -> None:
    s = load_settings()
    s.owner_ids.setdefault("console", "owner")  # the owner in this preview
    clock = SystemClock(s.timezone)
    persona = load_persona(s.persona_file)
    set_terms(me=persona.name, owner=persona.owner_title, who=persona.identity)
    builder = PromptBuilder(persona, s.conversation.max_reply_chars, dict(s.owner_ids))
    system = builder.system_prompt()
    if "--prompt" in sys.argv:
        print("=" * 20, f"System prompt ({len(system)} characters)", "=" * 20)
        print(system)
        print()
    preview_root = Path(__file__).resolve().parents[1] / "data" / "previews"
    preview_root.mkdir(parents=True, exist_ok=True)
    preview_dir = Path(tempfile.mkdtemp(prefix="persona-", dir=preview_root))
    print(f"Database of this preview: {preview_dir / 'usage.db'}")
    db = Database(f"sqlite+aiosqlite:///{(preview_dir / 'usage.db').as_posix()}")
    await db.migrate()
    router = build_router(s.llm, LLMCallRepo(db), clock)
    owner_id = s.owner_ids.get("console", "owner")
    total_in = total_out = succeeded = 0
    try:
        for i, (who, text) in enumerate(SAMPLES, 1):
            sender = owner_id if who == "owner" else "10000001"
            msg = InboundMessage(
                chat=ChatRef("console", "private", sender),
                sender_id=sender,
                sender_name="" if who == "owner" else "Stranger",
                segments=(Segment.text(text),),
                mentioned_me=True,
                platform_msg_id=f"preview-{i}",
                sent_at=clock.now(),
            )
            prompt = builder.build(inbound=msg, history=[], now=clock.now())
            if i == 1:
                print("Example of the situation notes added to a message:", prompt[-1].content.split("\n\n", 1)[1])
                print()
            try:
                r = await router.complete("chat_reply", prompt)
            except AllModelsFailed as e:
                print(f"[{who}] {text}\n   !! model call failed: {e}\n")
                continue
            total_in += r.prompt_tokens
            total_out += r.completion_tokens
            succeeded += 1
            reply = clean_reply(r.text, persona.name, s.conversation.max_reply_chars)
            if s.conversation.style_filter:  # tidy it like the real reply pipeline does, and say what the style check would object to
                issues = format_problems(reply, max_chars=s.conversation.max_reply_chars)
                if issues:
                    print(f"    (the style check would ask for a rewrite: {'; '.join(issues)})")
                reply = polish(reply)
            parts = split_reply(reply, s.conversation.max_reply_parts)
            label = (persona.owner_title or "Owner") if who == "owner" else "Stranger"
            print(f"{label}: {text}")
            for p in parts:
                print(f"    {persona.name}: {p}")
            print()
        print(f"{len(SAMPLES)} samples, {succeeded} answered, {len(SAMPLES) - succeeded} failed; {total_in} tokens in, {total_out} tokens out")
    finally:
        await router.aclose()
        await db.close()
    if succeeded != len(SAMPLES):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
