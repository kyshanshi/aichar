"""Show the character's current state: mood, energy, social battery, relationships and recent events.

Reads only; works while the program is running.
Usage, in the project root:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe scripts\\mood.py
"""
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from aichar.core.config import load_settings
from aichar.emotion.engine import EMOTION_WORDS, EMOTIONS, HOUR

sys.stdout.reconfigure(encoding="utf-8")
TZ = ZoneInfo(load_settings(env_file=None).timezone)


def fmt(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%m-%d %H:%M") if ts else "never"


def main() -> None:
    path = Path(load_settings().emotion.db_path)
    if not path.exists():
        print(f"No emotion data yet ({path} does not exist). It appears once the program has run with emotion.mode on or observe.")
        return
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    now = time.time()

    c = db.execute("SELECT * FROM core_state WHERE id=1").fetchone()
    if c is None:
        print("The database contains no state yet.")
        return
    print(f"State settled at {fmt(c['updated_at'])} (now {fmt(now)}; the values below are from that time, the program carries on from there with the next message)")
    print(f"  mood      pleasure {c['mood_p']:+.2f}  arousal {c['mood_a']:+.2f}  confidence {c['mood_d']:+.2f}")
    print(f"  energy {c['energy']:.2f}   social battery {c['social_need']:+.2f} (negative = talked a lot, wants to be alone)   sleep debt {c['sleep_debt']:.2f}")
    print(f"  mode {'wants to be alone' if c['mode'] == 'solitude' else 'normal'}")

    eps = db.execute("SELECT * FROM emotion_episodes").fetchall()
    print("\nEmotions that have not faded: " + ("" if eps else "none"))
    for e in eps:
        k = e["intensity0"] * 0.5 ** (max(0.0, now - e["created_at"]) / e["half_life"])
        print(f"  {EMOTION_WORDS.get(e['label'], e['label'])}  now {k:.2f} (started at {e['intensity0']:.2f}, "
              f"half-life {e['half_life'] / HOUR:.1f} h) because: {e['cause'] or '-'}  {fmt(e['created_at'])}")

    print("\nRelationships:")
    for r in db.execute("SELECT * FROM relationships ORDER BY familiarity DESC"):
        close = max(0.0, min(1.0, r["familiarity"] * (0.5 + 0.5 * r["affinity"])))
        print(f"  {r['name'] or r['person_id']:<10} [{r['role']}] closeness {close:.2f} (familiarity {r['familiarity']:.2f}, affinity {r['affinity']:+.2f}, "
              f"trust {r['trust']:.2f}) grudge {r['tension']:.2f}  {r['interaction_count']} interactions, last {fmt(r['last_interaction_at'])}")

    print("\nLast 10 events:")
    rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 10").fetchall()
    if not rows:
        print("  none")
    for ev in rows:
        flag = "" if ev["applied"] else " (confidence too low, not applied)"
        print(f"  {fmt(ev['ts'])}  {ev['type']:<10} desirability {ev['desirability']:+.1f}  judged by {ev['judged_by']:<7} "
              f"confidence {ev['confidence']:.2f}  {ev['summary'] or ''}{flag}")
    _ = EMOTIONS  # only makes sure the engine can be imported


main()
