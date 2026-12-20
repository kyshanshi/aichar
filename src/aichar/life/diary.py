"""Diary writing (optional each day depending on whether the character feels like writing).

Once each evening after `hour` while awake, decides whether to write today (stored in state so restarts do not repeat it):
more likely when something happy or upsetting happened today, less likely when tired.
When writing, generates a short entry in the character's voice from today's routine, chats, and emotional events,
saves it to data/life/diary/YYYY-MM-DD.md, and records a kind=diary memory so it can recall the entry if asked."""
from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

DAY_STARTS_AT = 5  # Matches day.py: before 5:00 AM counts as the previous day
DIARY_PROMPT = """You are {me}. Tonight you feel like writing a few lines in your diary, just for yourself.

Your day: {plan}
Chats today:
{episodes}
What made you feel something today: {feelings}

How to write it:
- First person, the way a real person writes a diary: casual, 80 to 180 words, no heading, no lists, no date (it is noted separately).
- Pick one or two things that really mattered to you today and say what you felt and thought; no running account of the day, no summary report, no phrases like “today was a fulfilling day”.
- Write only about what is mentioned above. Small plausible details are fine, but do not make up big things that did not happen today. Private things others told you may go in, since nobody else reads this.
- Refer to people by name or by what you call them ($OWNER is “$OWNER”); do not guess whether someone is a man or a woman.
Output just the diary text."""


class DiaryWriter:
    def __init__(self, *, router, state, memories, emotion=None, planner=None, persona_name: str = "$ME",
                 timezone_name: str = "UTC", folder: str | Path = "data/life/diary", hour: int = 21,
                 base_chance: float = 0.45, task: str = "chat_reply", rng: random.Random | None = None) -> None:
        self._router, self._state, self._memories = router, state, memories
        self._emotion, self._planner, self._me = emotion, planner, persona_name
        self._tz_name = timezone_name
        self._folder = Path(folder)
        self._hour, self._base, self._task = hour, base_chance, task
        self._rng = rng or random.Random()

    def chance(self, feelings: list[str], energy: float) -> float:
        """Whether the character feels like writing today: more likely after happy or upsetting events, less likely when tired."""
        p = self._base + min(0.3, 0.1 * len(feelings))
        if energy < 0.3:
            p -= 0.25
        return max(0.05, min(0.9, p))

    async def daily(self, local: datetime) -> bool:
        if local.hour < self._hour and local.hour >= DAY_STARTS_AT:
            return False
        day = f"{local - timedelta(hours=DAY_STARTS_AT):%Y-%m-%d}"
        if await self._state.get("diary.decided_day", "") == day:
            return False
        now_utc = local.astimezone(timezone.utc)
        start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=local.tzinfo) + timedelta(hours=DAY_STARTS_AT)
        feelings = self._emotion.recent_feelings(start.timestamp(), limit=6) if self._emotion is not None else []
        energy = 1.0
        if self._emotion is not None:
            try:
                energy = (await self._emotion.snapshot()).get("energy", 1.0)
            except Exception:
                pass
        p = self.chance(feelings, energy)
        want = self._rng.random() < p
        await self._state.set("diary.decided_day", day, now_utc)  # Mark today as decided first so a write failure does not retry repeatedly and burn tokens
        log.info("Diary decision: %s write today day=%s desire=%.2f", "will" if want else "will not", day, p)
        if not want:
            return False
        eps = await self._memories.between(("episode",), start.astimezone(timezone.utc), now_utc, limit=12)
        plan = ""
        if self._planner is not None:
            try:
                plan = self._planner.note(local.timestamp())
            except Exception:
                plan = ""
        from aichar.llm_router import AllModelsFailed, ChatMessage
        prompt = DIARY_PROMPT.format(me=self._me, plan=plan[:1800] or "(not noted)",
                                     episodes="\n".join(f"- {e.text[:450]}" for e in eps) or "(hardly talked to anyone today)",
                                     feelings="; ".join(feelings) or "(nothing in particular)")
        try:
            r = await self._router.complete(self._task, [ChatMessage("user", prompt)])
        except AllModelsFailed as e:
            log.warning("Failed to write diary: %s", e)
            return False
        text = r.text.strip().strip("“”\"")
        if len(text) < 60:
            return False
        self._folder.mkdir(parents=True, exist_ok=True)
        (self._folder / f"{day}.md").write_text(f"# {day}\n\n{text}\n", encoding="utf-8")
        await self._memories.put_single(kind="diary", scope=f"diary:{day}", text=text[:1200], subject_id="self",
                                        subject_name=self._me, created_at=now_utc, keywords="diary journal")
        log.info("Wrote diary day=%s length=%d", day, len(text))
        return True
