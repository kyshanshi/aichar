"""Character growth.

Preferences, opinions, and small habits evolve gradually through experience while core personality stays fixed.
Consolidated once daily from recent self-statements, daily summaries, web browsing, and notable emotional events,
proposing up to 3 changes. **Changes enter "pending" first and take effect only after the owner approves them**
(via scripts/growth.py). Rejected items are not proposed again.

Profile is stored in data/life/growth.json (human-readable and editable):
{"items": [{"id", "kind", "text", "why", "status": "pending"/"approved"/"rejected",
            "created": "YYYY-MM-DD", "last_seen": "YYYY-MM-DD", "decided": "YYYY-MM-DD"}], "last_run": "YYYY-MM-DD"}
kind: like / dislike / interest / opinion / habit / change (shifted from a prior trait)

Approved items reinforced within 45 days (or recently approved) are included in [Current situation]. Any error is isolated from chat."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

TASK = "life_plan"  # Shares the same route as daily scheduling (once per day)
KINDS = {"like": "likes", "dislike": "dislikes", "interest": "new interest", "opinion": "opinion", "habit": "habit",
         "change": "changed"}
MAX_NEW_PER_DAY = 3
MAX_PENDING = 12  # Skip proposing new items when too many are still pending
STALE_DAYS = 45  # Omit approved items from the prompt if not reinforced within this window (kept in profile)
SHOWN_MAX = 8
RUN_AFTER_HOUR = 10  # Consolidate once per day after 10:00 AM while awake

PROMPT = """You are sorting out the tastes and opinions the chat character “{me}” has slowly formed over the last few days (how the personality grows).
The core personality is fixed and must not change: {core}
Below is what happened to {me} in the last few days. Find small changes that the experiences themselves show: something {me} came to like or dislike,
a new interest, an opinion of {me}'s own about something, a small habit, or an earlier preference that changed.
Requirements:
- Each one needs concrete evidence (which day, what happened). Something mentioned once in passing, or other people's preferences, do not count.
- It is {me}'s own change, not someone else's; it does not contradict the core personality; no passing moods or states.
- Do not repeat what is already there (below), and do not bring up again what was rejected (marked “rejected”). One entry per matter is enough.
- Fewer is better: at most {n}, and an empty list if there is nothing.
Output JSON: {{"changes": [{{"kind": "like/dislike/interest/opinion/habit/change", "text": "one sentence starting with “{me}”, at most 20 words",
         "why": "the evidence, at most 25 words", "same": number of the existing entry this confirms again (0 for a new one)}}]}}
If it confirms an existing entry, give just its number and the evidence and copy its text. Output only JSON.
---
Already there:
{known}
---
What {me} said about itself in these days:
{self_facts}
---
Summaries of these days:
{days}
---
What really made {me} feel something in these days:
{feelings}
---
What {me} saw while browsing the web:
{seen}"""


class Growth:
    def __init__(self, *, path: str | Path, router=None, memories=None, emotion=None, persona_name: str = "$ME",
                 core: str = "", timezone: str = "UTC") -> None:
        self._path = Path(path)
        self._router = router
        self._memories = memories
        self._emotion = emotion
        self._me = persona_name
        self._core = core
        self._tz = ZoneInfo(timezone)
        self._cache: tuple[float, dict] | None = None

    # ------------------------------------------------------------------ Profile I/O (reloaded on mtime change since scripts also edit it)
    def load(self) -> dict:
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            return {"items": [], "last_run": ""}
        if self._cache and self._cache[0] == mtime:
            return self._cache[1]
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except ValueError:
            log.warning("Failed to read growth profile (%s), treating as empty", self._path)
            return {"items": [], "last_run": ""}
        data.setdefault("items", [])
        data.setdefault("last_run", "")
        self._cache = (mtime, data)
        return data

    def save(self, data: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self._path)
        self._cache = None

    def _today(self, now: datetime | None = None) -> str:
        return f"{(now or datetime.now(self._tz)).astimezone(self._tz):%Y-%m-%d}"

    # ------------------------------------------------------------------ Prompt formatting
    def note(self, now: datetime | None = None, topic: str | None = None) -> str:
        """topic: the other person's message. Only includes relevant items,
        since nobody brings up all their preferences constantly. Pass None to include all (for scripts and tests)."""
        data = self.load()
        today = datetime.strptime(self._today(now), "%Y-%m-%d")
        live = [it for it in data["items"] if it.get("status") == "approved"
                and (today - datetime.strptime(it.get("last_seen") or it.get("decided") or it["created"], "%Y-%m-%d")).days
                <= STALE_DAYS]
        if topic is not None:
            from aichar.memory.text import grams, relevance
            q = grams(topic) - grams(f"{self._me} $OWNER") - _COMMON
            live = [it for it in live if q and relevance(q, grams(it["text"]) - _COMMON) >= 0.33]
        if not live:
            return ""
        live.sort(key=lambda it: it.get("last_seen") or it["created"], reverse=True)
        return ("[Tastes and opinions you have slowly formed lately] (you do not go on about them or bring them up yourself; it fits the topic now, so mention it in passing if you feel like it, or not at all)\n"
                + "\n".join(f"- {it['text']}" for it in live[:SHOWN_MAX]))

    # ------------------------------------------------------------------ Daily consolidation
    def due(self, now: datetime) -> bool:
        local = now.astimezone(self._tz)
        return local.hour >= RUN_AFTER_HOUR and self.load().get("last_run") != self._today(local)

    async def daily(self, now: datetime) -> int:
        """Run daily consolidation if due; returns the number of newly added pending items."""
        if self._router is None or not self.due(now):
            return 0
        data = self.load()
        data["last_run"] = self._today(now)
        self.save(data)  # Record today's run first so errors do not retry repeatedly and burn tokens
        try:
            return await self._propose(now)
        except Exception:
            log.exception("Growth consolidation failed (chat unaffected)")
            return 0

    async def _gather(self, now: datetime) -> dict[str, str]:
        since = now - timedelta(days=3)
        self_facts, days, seen = [], [], []
        if self._memories is not None:
            for it in await self._memories.between(("self", "day", "seen"), since, now, limit=80):
                local = it.created_at.astimezone(self._tz)
                line = f"- {local:%m-%d} {it.text[:360]}"
                (self_facts if it.kind == "self" else days if it.kind == "day" else seen).append(line)
        feelings = []
        if self._emotion is not None:
            try:
                feelings = [f"- {x}" for x in self._emotion.recent_feelings(since.timestamp())]
            except Exception:
                log.exception("Failed to fetch recent emotion events, skipping them")
        return {"self_facts": "\n".join(self_facts[-40:]) or "(nothing)", "days": "\n".join(days) or "(nothing)",
                "feelings": "\n".join(feelings) or "(nothing)", "seen": "\n".join(seen[-10:]) or "(nothing)"}

    async def _propose(self, now: datetime) -> int:
        from aichar.llm_router import ChatMessage
        data = self.load()
        pending = [it for it in data["items"] if it.get("status") == "pending"]
        if len(pending) >= MAX_PENDING:
            log.info("Growth: already %d pending items, skipping new proposals", len(pending))
            return 0
        material = await self._gather(now)
        if all(v == "(nothing)" for v in material.values()):
            return 0
        known = "\n".join(f"{it['id']}. [{ {'approved': 'approved', 'pending': 'waiting for approval', 'rejected': 'rejected'}[it['status']] }] "
                          f"{it['text']}" for it in data["items"][-40:]) or "(nothing yet)"
        prompt = PROMPT.format(me=self._me, core=self._core or "(see the persona)", n=MAX_NEW_PER_DAY, known=known, **material)
        result = await self._router.complete(TASK, [ChatMessage("user", prompt)])
        changes = parse(result.text)
        today = self._today(now)
        by_id = {it["id"]: it for it in data["items"]}
        added = 0
        for ch in changes:
            old = by_id.get(ch["same"])
            if old is not None:  # Reinforced an existing item: update last_seen date (no approval needed)
                if old["status"] == "approved":
                    old["last_seen"] = today
                continue
            if added >= MAX_NEW_PER_DAY or any(_same(ch["text"], it["text"]) for it in data["items"]):
                continue
            nid = max((it["id"] for it in data["items"]), default=0) + 1
            item = {"id": nid, "kind": ch["kind"], "text": ch["text"], "why": ch["why"], "status": "pending",
                    "created": today, "last_seen": today, "decided": ""}
            data["items"].append(item)
            by_id[nid] = item
            added += 1
        self.save(data)
        if added:
            log.info("Growth: added %d new items pending owner approval", added)
        return added

    # ------------------------------------------------------------------ Approval (for scripts)
    def decide(self, ids: list[int], approve: bool, now: datetime | None = None) -> list[dict]:
        data = self.load()
        done = []
        for it in data["items"]:
            if it["id"] in ids:
                it["status"] = "approved" if approve else "rejected"
                it["decided"] = self._today(now)
                done.append(it)
        self.save(data)
        return done

    def edit(self, item_id: int, text: str) -> dict | None:
        data = self.load()
        for it in data["items"]:
            if it["id"] == item_id:
                it["text"] = text
                self.save(data)
                return it
        return None


def _common_grams() -> frozenset[str]:
    from aichar.memory.text import grams
    return grams("today tomorrow yesterday lately kind start feel think like likes dislikes bit notice decide time day new")


_COMMON = _common_grams()  # Ignore overly common words when matching topics


def _same(a: str, b: str) -> bool:
    from aichar.memory.text import grams, similarity
    return similarity(grams(a), grams(b)) >= 0.6


def parse(raw: str) -> list[dict]:
    text = (raw or "").strip()
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return []
    out = []
    for c in data.get("changes") or [] if isinstance(data, dict) else []:
        if not isinstance(c, dict):
            continue
        kind = str(c.get("kind") or "")
        body = str(c.get("text") or "").strip()[:180]
        if kind not in KINDS or not body:
            continue
        try:
            same = int(c.get("same") or 0)
        except (TypeError, ValueError):
            same = 0
        out.append({"kind": kind, "text": body, "why": str(c.get("why") or "").strip()[:240], "same": same})
    return out
