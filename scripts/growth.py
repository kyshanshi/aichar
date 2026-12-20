"""How the personality grows: show proposed changes, approve, reject or reword them.

    $env:PYTHONPATH="src"
    .\\.venv\\Scripts\\python.exe scripts\\growth.py               # list everything, waiting ones first
    .\\.venv\\Scripts\\python.exe scripts\\growth.py --ok 1 3      # approve 1 and 3 (from the next reply on, no restart)
    .\\.venv\\Scripts\\python.exe scripts\\growth.py --no 2        # reject 2 (it will not come up again)
    .\\.venv\\Scripts\\python.exe scripts\\growth.py --edit 1 "Finn likes grilled cheese"   # reword it, keep its status
    .\\.venv\\Scripts\\python.exe scripts\\growth.py --run         # look for changes now (normally once a day after 10:00)

The data is in data/life/growth.json. --run only reads the databases and makes one model call.
"""
import asyncio
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from aichar.core.config import load_settings
from aichar.life.growth import KINDS, Growth

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
STATUS = {"pending": "waiting for approval", "approved": "approved", "rejected": "rejected"}


class _Feelings:
    """Reads the event table of the emotion database without loading the engine, which would write to it."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def recent_feelings(self, since_ts: float, limit: int = 20) -> list[str]:
        con = sqlite3.connect(f"file:{self._path.as_posix()}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT summary, desirability FROM events WHERE applied=1 AND ts>? AND "
                               "ABS(desirability)>=0.3 ORDER BY ts DESC LIMIT ?", (since_ts, limit)).fetchall()
        finally:
            con.close()
        return [f"{'pleased' if d > 0 else 'upset'}: {s}" for s, d in rows if s]


def show(g: Growth) -> None:
    items = g.load()["items"]
    if not items:
        print("No changes recorded yet.")
        return
    order = {"pending": 0, "approved": 1, "rejected": 2}
    for it in sorted(items, key=lambda x: (order.get(x["status"], 3), x["id"])):
        print(f"{it['id']:>3}. [{STATUS.get(it['status'], it['status'])}] {KINDS.get(it['kind'], it['kind'])}: "
              f"{it['text']}\n      because: {it.get('why') or '-'} (proposed {it['created']}"
              + (f", decided {it['decided']}" if it.get("decided") else "") + ")")


async def run(g_path: str) -> None:
    from aichar.core.clock import SystemClock
    from aichar.character import load_persona
    from aichar.core.terms import set_terms
    from aichar.llm_router import build_router
    from aichar.storage import Database, LLMCallRepo, MemoryRepo
    s = load_settings(env_file=".env")
    clock = SystemClock(s.timezone)
    persona = load_persona(s.persona_file)
    set_terms(me=persona.name, owner=persona.owner_title, who=persona.identity)
    db = Database(s.database_url)
    usage = Database(f"sqlite+aiosqlite:///{(ROOT / 'data' / 'previews' / 'growth-usage.db').as_posix()}")
    await usage.migrate()
    router = build_router(s.llm, LLMCallRepo(usage), clock)
    g = Growth(path=g_path, router=router, memories=MemoryRepo(db), emotion=_Feelings(ROOT / s.emotion.db_path),
               persona_name=persona.name, core="; ".join(persona.personality), timezone=s.timezone)
    try:
        data = g.load()
        data["last_run"] = ""  # started by hand: run even if it already ran today
        g.save(data)
        n = await g.daily(clock.now().replace(hour=max(clock.now().hour, 10)))
        print(f"{n} new, waiting for approval.\n")
        show(g)
    finally:
        await router.aclose()
        await db.close()
        await usage.close()


def main() -> None:
    args = sys.argv[1:]
    s = load_settings()
    g = Growth(path=ROOT / s.life.growth_file, timezone=s.timezone)
    if "--run" in args:
        asyncio.run(run(str(ROOT / s.life.growth_file)))
    elif "--ok" in args or "--no" in args:
        ok = "--ok" in args
        ids = [int(a) for a in args[args.index("--ok" if ok else "--no") + 1:] if a.isdigit()]
        for it in g.decide(ids, ok, datetime.now()):
            print(f"{'Approved' if ok else 'Rejected'}: {it['id']}. {it['text']}")
    elif "--edit" in args:
        i = args.index("--edit")
        it = g.edit(int(args[i + 1]), args[i + 2])
        print(f"Changed: {it['id']}. {it['text']}" if it else "No such entry")
    else:
        show(g)


if __name__ == "__main__":
    main()
