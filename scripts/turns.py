"""Show the log of reply turns in readable form. Needs conversation.turn_log_dir in config/settings.yaml, e.g. data/turns.

    $env:PYTHONPATH="src"
    .\\.venv\\Scripts\\python.exe scripts\\turns.py                    # the last 10 turns of today
    .\\.venv\\Scripts\\python.exe scripts\\turns.py 23:10              # 10 minutes before and after 23:10 today
    .\\.venv\\Scripts\\python.exe scripts\\turns.py -k dinner          # received or sent text contains this word
    .\\.venv\\Scripts\\python.exe scripts\\turns.py -d 2026-11-15 -n 30   # the last 30 turns of that day
    .\\.venv\\Scripts\\python.exe scripts\\turns.py --who Robin        # only with this person (or group id)
    .\\.venv\\Scripts\\python.exe scripts\\turns.py --changed          # only turns the review changed
    .\\.venv\\Scripts\\python.exe scripts\\turns.py --stats            # review statistics for today
    .\\.venv\\Scripts\\python.exe scripts\\turns.py --full             # with the notes in the prompt and the think-first analysis

Each turn shows what was received, the first draft, every check and what was sent. The last line says where to look if a reply
went wrong:
  - the review changed nothing: the first draft went out, so the problem comes from generation
  - the review removed or rewrote something: if the first draft was fine and the sent one is worse, the review is to blame
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from aichar.core.config import load_settings

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
SETTINGS = load_settings(env_file=None)
TZ = ZoneInfo(SETTINGS.timezone)


def one_line(text: str, n: int = 200) -> str:
    t = (text or "").replace("\n", " / ").strip()
    return t if len(t) <= n else t[:n] + "..."


def load(day: str) -> list[dict]:
    folder = ROOT / (SETTINGS.conversation.turn_log_dir or "data/turns")
    f = folder / f"{day}.jsonl"
    if not f.exists():
        have = ", ".join(p.stem for p in sorted(folder.glob("*.jsonl"))) or "(none at all)"
        raise SystemExit(f"No record of {day}. Available: {have}")
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def chat_name(r: dict) -> str:
    chat = r.get("chat") or ""
    kind, _, cid = chat.rpartition(":")
    if "group" in kind:
        return f"group {cid}" + (f", {r['sender']}" if r.get("sender") else "")
    return f"direct {r.get('sender') or cid}"


def review_steps(r: dict) -> list[dict]:
    return [s for s in r.get("steps", []) if s.get("stage", "").startswith("review:")]


def verdict(r: dict) -> str:
    out = r.get("outcome")
    if out == "stale":
        return "this draft was not sent: they wrote more, and everything was answered together (see the next turn)"
    rev = review_steps(r)
    if not rev:
        return "not reviewed"
    stage = rev[-1]["stage"]
    if "nothing wrong" in stage or "call failed" in stage:
        return "the review changed nothing and the first draft went out -> any problem was there from the start (generation)"
    if "staying silent this turn" in stage:
        return "the review removed everything and nothing was sent -> if an answer was due, the review is to blame"
    if "sending the first draft" in stage:
        return "the review wanted to remove everything, but an answer was expected, so the first draft went out"
    if "too little left" in stage:
        return "removing lines would have left only a word or two, so it was rewritten -> if it got worse, the review is to blame"
    return "the review changed it: first draft fine and the sent one worse -> the review; first draft already bad -> generation"


def show(r: dict, full: bool) -> None:
    ts = (r.get("ts") or "")[11:19]
    print(f"=== {ts}  {chat_name(r)}  [{ {'sent': 'sent', 'silent': 'not answered', 'stale': 'discarded', 'error': 'error'}.get(r.get('outcome'), r.get('outcome'))}]")
    print(f"  received: {one_line(r.get('incoming'))}")
    if full and r.get("insight"):
        print(f"  think first: {one_line(r['insight'], 400)}")
    if full and r.get("notes"):
        print(f"  notes in the prompt: {one_line(r['notes'], 600)}")
    print(f"  first draft: {one_line(r.get('draft'))}")
    for s in r.get("steps", []):
        stage = s.get("stage", "")
        if stage in ("tidied", "final clean-up") and not full:
            continue  # only blank lines and punctuation, usually not interesting
        bits = []
        if s.get("problems"):
            bits.append("; ".join(s["problems"]) if isinstance(s["problems"], list) else str(s["problems"]))
        if s.get("issues"):
            bits.append("; ".join(s["issues"]) if isinstance(s["issues"], list) else str(s["issues"]))
        if s.get("dropped"):
            bits.append("removed: " + "; ".join(s["dropped"]))
        if s.get("after") is not None and s.get("before") is not None and s["after"] != s["before"]:
            bits.append(f"now: {one_line(s['after'], 120)}")
        elif s.get("rewritten"):
            bits.append(f"rewritten: {one_line(s['rewritten'], 120)}")
        print(f"  - {stage}" + (f"  {one_line(' | '.join(bits), 300)}" if bits else ""))
    sent = r.get("sent") or (r.get("final") if r.get("outcome") == "sent" else "")
    print(f"  sent: {one_line(sent) if sent else '(nothing)'}")
    print(f"  -> {verdict(r)}")
    print()


def stats(rows: list[dict], day: str) -> None:
    c = Counter()
    for r in rows:
        rev = review_steps(r)
        if r.get("outcome") == "stale":
            c["discarded"] += 1
        elif not rev:
            c["not reviewed"] += 1
        else:
            st = rev[-1]["stage"].replace("review: ", "")
            c["nothing left" if "nothing left" in st else st] += 1
    total = len(rows)
    print(f"{day}: {total} turns")
    for k, v in c.most_common():
        print(f"  {k:<12} {v:>4}  ({v / total:.0%})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Show the log of reply turns")
    ap.add_argument("time", nargs="?", help="a time, e.g. 23:10 (shows --window minutes around it)")
    ap.add_argument("-d", "--date", help="a day, e.g. 11-24 or 2026-11-24; today by default")
    ap.add_argument("-k", "--keyword", help="only turns that contain this word, received or sent")
    ap.add_argument("--who", help="only with this person (name) or group id")
    ap.add_argument("-n", "--num", type=int, default=10, help="show at most this many turns (default 10)")
    ap.add_argument("--window", type=int, default=10, help="minutes before and after the time (default 10)")
    ap.add_argument("--changed", action="store_true", help="only turns the review changed")
    ap.add_argument("--stats", action="store_true", help="only statistics")
    ap.add_argument("--full", action="store_true", help="also show the notes in the prompt, the think-first analysis and the clean-up steps")
    a = ap.parse_args()

    today = datetime.now(TZ)
    day = today.strftime("%Y-%m-%d")
    if a.date:
        day = a.date if len(a.date) == 10 else f"{today.year}-{a.date}"
    rows = load(day)
    if a.stats:
        stats(rows, day)
        return
    if a.time:
        hh, mm = (int(x) for x in a.time.split(":"))
        center = hh * 60 + mm

        def near(r):
            t = r.get("ts", "")[11:16]
            return t and abs(int(t[:2]) * 60 + int(t[3:5]) - center) <= a.window
        rows = [r for r in rows if near(r)]
    if a.keyword:
        rows = [r for r in rows if a.keyword in (r.get("incoming") or "") + (r.get("sent") or "") + (r.get("draft") or "")]
    if a.who:
        rows = [r for r in rows if a.who in (r.get("sender") or "") or a.who in (r.get("chat") or "")]
    if a.changed:
        rows = [r for r in rows if any("after" in s and s["after"] != s.get("before") for s in review_steps(r))]
    if not rows:
        print("No matching turns")
        return
    for r in rows[-a.num:]:
        show(r, a.full)


if __name__ == "__main__":
    main()
