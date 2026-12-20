"""Character daily routine: a persistent life profile plus a per-day schedule.

To keep daily life consistent instead of improvised on the fly:
- The life profile is generated once and saved to data/life/profile.md so the owner can edit it directly.
- Each day's schedule is generated once via a model call and stored in the state table (persists across restarts).
- Each reply prompt includes the profile, today's schedule, current activity, and yesterday's activities.
Self-statements recorded by the memory module (kind="self") are also fed into schedule generation for continuity."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from aichar.llm_router import AllModelsFailed, ChatMessage

log = logging.getLogger(__name__)

TASK_PLAN = "life_plan"
TASK_FALLBACK = "chat_reply"
DAY_STARTS_AT = 5  # Hours before 05:00 count as the previous day (staying up past midnight is still 'today')
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")

PROFILE_PROMPT = """You are filling in how a chat character spends ordinary days. The character:
{persona}
{said}
Write the background of this character's life in one paragraph of at most 90 words, no bullet points: what kind of place they live in (no specific city or place names), what they mainly do or live on, two or three daily habits, and two or three places they often go.
Requirements:
- Ordinary, plain and believable, in keeping with the personality, like the everyday life of a real person; nothing dramatic.
- No age, gender, origin or family; nothing about “{owner}” (that is set elsewhere).
- No specific book or work titles, brands or real people.
- No contradiction with what they have already said (above).
Output just the paragraph."""

PLAN_PROMPT = """You are planning today for a chat character. The character:
{persona}
Background of their life: {profile}
{said}
{yesterday}
Today is {weekday}, {date}. They got up at {wake} and plan to go to bed around {bed}.
Plan their day from getting up until bedtime as a JSON array with 9 to 13 entries in order of time, each {{"t": "start HH:MM", "end": "end HH:MM", "do": "what they do"}} in 24-hour time. The first entry is getting up, at exactly {wake}.
Go on until about an hour before bedtime: dinner and the evening must be there too, do not stop in the afternoon.
Requirements:
- {work}
- Include one or two stretches of browsing the web or scrolling on the phone (after lunch, when tired of working, in the evening), without saying what exactly they looked at.
- Give everything a sensible length: shops, groceries and walks usually take twenty minutes to an hour, meals about half an hour, work one or two hours. The time between two entries is spent at home or on the way and does not need an entry.
- "do" has at most 10 words, is concrete ("labelling the new arrivals" rather than "working") and written as something being done or done.
- Plain and real, like an ordinary person's unhurried day that fits the personality and background; one or two unimportant little things may happen (something cannot be found, being called over to help, finding something tasty), nothing big.
- **Do not repeat the last few days**: do most things differently from before; once or twice a week is enough for the same place; vary breakfast and lunch as well.
  Little incidents that came up again and again in the last days do not appear today.
- “Already said” is only there to avoid contradictions, not something to do again today.
- No specific real people, book or work titles, or brands; people they run into are just “the noodle shop owner” or “a regular”, without names; no meetings or plans with others (those come from real chats).
Output only JSON, no explanation."""
WORK_WEEKDAY = ("Today is a workday: plan two or three stretches of the work from the background, four to five hours in total. The work is concrete and each stretch is different; "
                "it may continue something unfinished from the last days (decide how far it gets).")
WORK_WEEKEND = ("Today is a weekend day: usually no work (unless the background says they work weekends; now and then a short stretch of under an hour); they can sleep in, go somewhere further away "
                "(a market, a park, a ride to another part of town), or spend time on a hobby at home. The two weekend days should not be alike.")
RECENT_DAYS = 3  # Include schedules from the past few days to avoid repetitive plans

NOTE_RULE = (
    "This is your real day and what you are doing right now. If someone asks what you are up to, what you did today or how you usually spend your days, go by this; "
    "you can add small plausible details as long as they do not contradict it. If nobody asks, do not report it. "
    "Where you said you were or what you said you were doing earlier in a chat was true then: time has passed, things get finished and you move on, "
    "so do not stay in one place for an implausibly long time, and do not do things ahead of their time."
)
DEFAULT_BLOCK_MIN = 60  # Fallback max duration (1h) for legacy schedule entries without an end time


def _minutes(hhmm: str) -> int:
    m = _HHMM.match(hhmm.strip())
    if not m:
        raise ValueError(hhmm)
    total = int(m.group(1)) * 60 + int(m.group(2))
    return total + 1440 if total < DAY_STARTS_AT * 60 else total  # Sort after-midnight hours at the end of the day


class DayPlanner:
    def __init__(
        self,
        *,
        state: Any,  # StateRepo
        router: Any,  # LLMRouter
        persona: Any,
        memories: Any = None,  # Optional MemoryRepo
        timezone: str = "UTC",
        profile_path: str | Path = "data/life/profile.md",
    ) -> None:
        self._state = state
        self._router = router
        self._persona = persona
        self._memories = memories
        self._tz = ZoneInfo(timezone)
        self._profile_path = Path(profile_path)
        self._plans: dict[str, list[dict]] = {}
        self._retry_at = 0.0

    # ------------------------------------------------------------------ Helpers
    def day_of(self, ts: float) -> str:
        return f"{datetime.fromtimestamp(ts, self._tz) - timedelta(hours=DAY_STARTS_AT):%Y-%m-%d}"

    def profile(self) -> str:
        try:
            lines = self._profile_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return ""
        return " ".join(ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))[:1200]

    def _persona_text(self) -> str:
        p = self._persona
        parts = [f"Name: {p.name}. {p.identity}", "Personality: " + "; ".join(p.personality)]
        for title, items in p.extra_sections.items():
            parts.append(f"{title}: " + "; ".join(items))
        return "\n".join(parts)

    async def _said(self) -> str:
        if self._memories is None:
            return ""
        try:
            facts = await self._memories.self_facts(limit=12)
        except Exception:
            log.exception("Failed to read character self-statements")
            return ""
        return "Already said about themselves to others: " + "; ".join(f.text for f in facts) if facts else ""

    async def _ask(self, prompt: str) -> str | None:
        task = TASK_PLAN if self._router.has_route(TASK_PLAN) else TASK_FALLBACK
        try:
            return (await self._router.complete(task, [ChatMessage("user", prompt)])).text.strip()
        except AllModelsFailed as e:
            log.warning("Daily routine generation call failed: %s", e)
            return None

    async def _load(self, day: str) -> list[dict]:
        if day not in self._plans:
            data = await self._state.get(f"life.day:{day}")
            self._plans[day] = data.get("blocks", []) if isinstance(data, dict) else []
        return self._plans[day]

    @staticmethod
    def parse(raw: str) -> list[dict]:
        """Parse model output into chronologically sorted [{"t", "do"}] items; drops malformed entries and returns empty if fewer than 3 remain."""
        try:
            data = json.loads(raw[raw.index("["): raw.rindex("]") + 1])
        except ValueError:
            return []
        out = []
        for j in data if isinstance(data, list) else []:
            try:
                t, do = str(j["t"]).strip(), str(j["do"]).strip()
                _minutes(t)
            except (KeyError, TypeError, ValueError):
                continue
            if not do:
                continue
            block = {"t": f"{int(t.split(':')[0]):02d}:{t.split(':')[1]}", "do": do[:90]}
            end = str(j.get("end") or "").strip() if isinstance(j, dict) else ""
            try:
                if end and _minutes(end) > _minutes(t):
                    block["end"] = f"{int(end.split(':')[0]):02d}:{end.split(':')[1]}"
            except ValueError:
                pass
            out.append(block)
        out.sort(key=lambda b: _minutes(b["t"]))
        return out[:13] if len(out) >= 3 else []  # Cap at 13 blocks to leave enough room for evening entries

    # ------------------------------------------------------------------ Generation
    async def ensure(self, now: float, wake: float, bed: float) -> bool:
        """Generate the life profile and today's schedule if needed. Returns whether today has a schedule; retries in 30 minutes on failure."""
        day = self.day_of(now)
        local = datetime.fromtimestamp(now, self._tz) - timedelta(hours=DAY_STARTS_AT)
        yesterday = await self._load(f"{local - timedelta(days=1):%Y-%m-%d}")  # Preload for note()
        if await self._load(day):
            return True
        if now < self._retry_at:
            return False
        self._retry_at = now + 1800
        owner = self._persona.owner_title or "the owner"
        said = await self._said()
        profile = self.profile()
        if not profile:
            text = await self._ask(PROFILE_PROMPT.format(persona=self._persona_text(), said=said, owner=owner))
            if not text:
                return False
            self._profile_path.parent.mkdir(parents=True, exist_ok=True)
            self._profile_path.write_text(
                "# The background of $ME's life: how ordinary days go. Generated on the first run and never changed automatically after that.\n"
                "# You can edit the paragraph below (lines starting with # do not count). The next daily plan uses it, no restart needed.\n"
                "# If you delete this file, a new one is generated.\n\n" + text[:1200] + "\n", encoding="utf-8")
            profile = self.profile()
            log.info("Generated life profile chars=%d", len(profile))
        recent = []  # Passing only yesterday causes schedules to converge and repeat across days
        for k in range(RECENT_DAYS, 0, -1):
            d = local - timedelta(days=k)
            blocks = yesterday if k == 1 else await self._load(f"{d:%Y-%m-%d}")
            if blocks:
                recent.append(f"{'Yesterday' if k == 1 else f'{k} days ago'} ({_WEEKDAYS[d.weekday()]}): " + "; ".join(
                    f"{b['t']} {b['do']}" for b in blocks))
        raw = await self._ask(PLAN_PROMPT.format(
            persona=self._persona_text(), profile=profile, said=said,
            yesterday=("The last few days went like this:\n" + "\n".join(recent)) if recent else "",
            work=WORK_WEEKEND if local.weekday() >= 5 else WORK_WEEKDAY,
            date=f"{local:%B} {local.day}", weekday=_WEEKDAYS[local.weekday()],
            wake=f"{datetime.fromtimestamp(wake, self._tz):%H:%M}", bed=f"{datetime.fromtimestamp(bed, self._tz):%H:%M}",
        ))
        blocks = self.parse(raw or "")
        if not blocks:
            log.warning("Failed to generate today's schedule; retrying in 30 minutes")
            return False
        self._plans[day] = blocks
        await self._state.set(f"life.day:{day}", {"blocks": blocks}, datetime.fromtimestamp(now, self._tz))
        self._retry_at = 0.0
        log.info("Generated today's schedule day=%s items=%d", day, len(blocks))
        return True

    # ------------------------------------------------------------------ Prompt formatting
    @staticmethod
    def _end_of(block: dict, nxt: dict | None) -> int:
        """Return an item's end time: uses end if present, otherwise caps at 1 hour and never past the next item's start."""
        start = _minutes(block["t"])
        if block.get("end"):
            return _minutes(block["end"])
        cap = start + DEFAULT_BLOCK_MIN
        return min(cap, _minutes(nxt["t"])) if nxt else cap

    def _now_doing(self, today: list[dict], cur: int, local: datetime) -> str:
        """Describe the current activity: in progress if within an item's window, or idle/in transit between items.
        Avoid treating the most recently started item as ongoing indefinitely when only start times exist."""
        started = [i for i, b in enumerate(today) if _minutes(b["t"]) <= cur]
        if not started:
            return ""
        i = started[-1]
        b, nxt = today[i], (today[i + 1] if i + 1 < len(today) else None)
        end = self._end_of(b, nxt)
        if cur < end:
            return (f"It is {local:%H:%M} now and you are at this: {b['do']} (since {b['t']}, until about {end // 60 % 24:02d}:{end % 60:02d}; "
                    "what comes after has not happened yet).")
        later = f"next is {nxt['do']} at {nxt['t']}, which has not started" if nxt else "everything planned for today is done"
        return (f"It is {local:%H:%M} now. You finished “{b['do']}” around {end // 60 % 24:02d}:{end % 60:02d} "
                f"and are just at home (or on the way back); {later}.")

    def doing(self, now: float) -> str:
        """Activity currently in progress (within a scheduled block); empty between blocks or when nothing is scheduled today."""
        today = self._plans.get(self.day_of(now)) or []
        local = datetime.fromtimestamp(now, self._tz)
        cur = _minutes(f"{local:%H:%M}")
        started = [i for i, b in enumerate(today) if _minutes(b["t"]) <= cur]
        if not started:
            return ""
        i = started[-1]
        b, nxt = today[i], (today[i + 1] if i + 1 < len(today) else None)
        return str(b.get("do", "")) if cur < self._end_of(b, nxt) else ""

    def note(self, now: float, asleep: bool = False, yesterday: bool = True) -> str:
        """Lines to include in [Current situation]. Uses only the in-memory schedule; no database or model calls."""
        profile = self.profile()
        day = self.day_of(now)
        today = self._plans.get(day) or []
        if not profile and not today:
            return ""
        lines = [f"[Your life] {profile}"] if profile else []
        if today:
            local = datetime.fromtimestamp(now, self._tz)
            cur = _minutes(f"{local:%H:%M}")
            line = "[Your day] " + "; ".join(f"{b['t']}{'–' + b['end'] if b.get('end') else ''} {b['do']}"
                                            for b in today) + ". "
            if not asleep:
                line += self._now_doing(today, cur, local)
            lines.append(line)
        yday = self._plans.get(f"{datetime.strptime(day, '%Y-%m-%d') - timedelta(days=1):%Y-%m-%d}") or []
        if yday and yesterday:  # Timeline hint: only included when past events come up (~275 chars per turn)
            lines.append("[Yesterday] " + "; ".join(b["do"] for b in yday)[:360] + ".")
        lines.append(NOTE_RULE)
        return "\n".join(lines)
