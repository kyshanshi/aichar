"""Show and manage the character's long-term memories.

Usage, in the project root, after $env:PYTHONPATH="src":
    .\\.venv\\Scripts\\python.exe scripts\\memory.py                list all memories
    .\\.venv\\Scripts\\python.exe scripts\\memory.py exam           only those containing "exam"
    .\\.venv\\Scripts\\python.exe scripts\\memory.py --all          include disabled ones
    .\\.venv\\Scripts\\python.exe scripts\\memory.py --forget 12    disable memory 12 (no longer recalled, not deleted)
    .\\.venv\\Scripts\\python.exe scripts\\memory.py --restore 12   enable it again
"""
import asyncio
import sys
from zoneinfo import ZoneInfo

from aichar.core.config import load_settings
from aichar.storage import Database, MemoryRepo

sys.stdout.reconfigure(encoding="utf-8")
TZ = ZoneInfo(load_settings(env_file=None).timezone)


async def main() -> None:
    args = sys.argv[1:]
    db = Database(load_settings().database_url)
    await db.migrate()
    repo = MemoryRepo(db)
    try:
        for flag, active in (("--forget", False), ("--restore", True)):
            if flag in args:
                mid = int(args[args.index(flag) + 1])
                ok = await repo.set_active(mid, active)
                print(f"Memory {mid} {'restored' if active else 'disabled'}." if ok else f"There is no memory {mid}.")
                return
        keyword = next((a for a in args if not a.startswith("--")), "")
        items = [m for m in await repo.list_all(include_inactive="--all" in args) if keyword in m.text]
        if not items:
            print("No memories." if not keyword else f"No memory contains “{keyword}”.")
            return
        for m in items:
            flag = "" if m.active else " (disabled)"
            who = f" about: {m.subject_name}" if m.subject_name else ""
            print(f"#{m.id:<4} {m.created_at.astimezone(TZ):%m-%d %H:%M} [{m.kind}] "
                  f"importance {m.importance:.1f}, recalled {m.recall_count} times, from {m.scope}{who}{flag}\n      {m.text}")
        print(f"\n{len(items)} in total")
    finally:
        await db.close()


asyncio.run(main())
