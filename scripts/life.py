"""Show the character's sleep, plan for the day and urge to write to people. Reads only, changes nothing.

Usage, in the project root:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe scripts\\life.py
"""
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from aichar.core.config import load_settings

sys.stdout.reconfigure(encoding="utf-8")
TZ = ZoneInfo(load_settings(env_file=None).timezone)


def fmt(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%m-%d %H:%M") if ts else "-"


def main() -> None:
    db = sqlite3.connect("file:data/aichar.db?mode=ro", uri=True)
    row = db.execute("SELECT value_json FROM state WHERE key='life.state'").fetchone()
    if not row:
        print("No sleep record yet (life is switched off, or the program has not run).")
        return
    st = json.loads(row[0])
    now = datetime.now(timezone.utc).timestamp()
    if st.get("asleep"):
        status = "was woken up, awake for the moment" if now < st.get("woken_until", 0) else "asleep"
    else:
        status = "awake"
    print(f"Now ({fmt(now)}): {status}")
    print(f"This night ({st.get('night')}): to bed {fmt(st.get('bed', 0))}, up {fmt(st.get('wake', 0))} (planned)")
    print(f"Last woke up: {fmt(st.get('woke_at', 0))}")
    print(f"Wrote first today: {st.get('reach_count', 0)} times ({st.get('reach_day') or '-'})")
    day = (datetime.fromtimestamp(now, TZ) - timedelta(hours=5)).strftime("%Y-%m-%d")
    plan = db.execute("SELECT value_json FROM state WHERE key=?", (f"life.day:{day}",)).fetchone()
    print()
    print(f"The day ({day}): " + ("not planned yet" if not plan else ""))
    for b in (json.loads(plan[0]).get("blocks", []) if plan else []):
        print(f"  {b['t']}  {b['do']}")
    print()
    try:
        with open("data/life/profile.md", encoding="utf-8") as f:
            body = " ".join(x.strip() for x in f if x.strip() and not x.startswith("#"))
        print("Background of its life (can be edited in data/life/profile.md):")
        print("  " + body)
    except OSError:
        print("Background of its life: not generated yet")
    print()
    missed = st.get("missed") or {}
    print("Chats that came in while it slept and are not answered yet: " + ("none" if not missed else ", ".join(f"{k} ({len(v)})" for k, v in missed.items())))
    print()
    reach_report()


def reach_report() -> None:
    """Who it may write to first and the current urge score for each (computed on a temporary copy of the emotion database)."""
    import shutil
    import tempfile
    from pathlib import Path

    from aichar.emotion import engine as se

    s = load_settings(env_file=None)
    life = s.life
    owner = s.owner_ids.get("console", "")
    targets = ([owner] if owner else []) + [t for t in life.proactive_targets if t != owner]
    print(f"Writing first: {'on' if life.proactive and life.enabled else 'off'}; people (owner + proactive_targets): {', '.join(targets) or 'none'}; "
          f"at most {life.proactive_max_per_day} times a day in total")
    src = Path(s.emotion.db_path)
    if not src.exists():
        return
    tmp = Path(tempfile.mkdtemp()) / "s.db"
    for ext in ("", "-wal", "-shm"):
        if Path(f"{src}{ext}").exists():
            shutil.copyfile(f"{src}{ext}", f"{tmp}{ext}")
    eng = se.Engine(str(tmp))
    now = datetime.now(timezone.utc).timestamp()
    print(f"It writes when the urge reaches {se.REACH_THRESHOLD} (at least {se.REACH_COOLDOWN / 3600:g} hours apart per person); "
          f"people on the list get {life.proactive_target_boost:g} on top:")
    for acc in targets:
        pid = f"console:{acc}"
        r = eng.rel(pid)
        score, ok = eng.reach_score(pid, now, eng.share_urge(now))
        boost = 0.0 if acc == owner else life.proactive_target_boost
        if boost:  # same calculation as reach() in emotion/service.py
            score += boost
            ok = (score >= se.REACH_THRESHOLD and now - r.last_proactive_at >= se.REACH_COOLDOWN
                  and eng.core.mode == "normal" and not eng.sleep_time(now))
        who = "owner" if acc == owner else (r.name or acc)
        extra = f" (including +{boost:g})" if boost else ""
        print(f"  {who} ({acc}): now {score:+.2f}{extra}, closeness {r.closeness:.2f}" + (", would write" if ok else ""))
    eng.db.close()
    shutil.rmtree(tmp.parent, ignore_errors=True)


main()
