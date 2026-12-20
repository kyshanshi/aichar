"""Daily rhythm: sleep, wake-ups, morning/night greetings, proactive outreach, and periodic memory consolidation.

This module only handles scheduling: when to sleep, when to wake, whether to reply now, and whether to reach out.
- Energy and sleep debt are still computed by the emotion engine; this module reports actual sleep/wake times to it.
- Actual speech (goodnight, good morning, proactive outreach, wake-up catch-up) is delegated to the reply pipeline; this module only decides when to speak.
- All checks are pure logic with no model calls; the reply model is called only when actually speaking.

State is persisted in the main DB state table (key life.state) so the same night's sleep/wake times survive restarts."""
from __future__ import annotations

import asyncio
import logging
import random
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from aichar.core.clock import Clock
from aichar.core.config import LifeConfig
from aichar.core.events import ChatRef, InboundMessage

log = logging.getLogger(__name__)
_PAST_TALK = re.compile(r"(?i)\byesterday\b|\blast night\b|\bthe other day\b|\bthat day\b|\b(?:past|last) (?:few|couple of) days\b|\bthese days\b|\bdays ago\b|\blast time\b|\bbefore\b|\bearlier\b|\bjust now\b|\b(?:did|done) (?:you (?:do )?)?today\b|\bday (?:been|go|was)\b")
# Idle activities: treated as free while doing these
_LEISURE = re.compile(r"(?i)\b(?:read(?:ing)?|rest(?:ing)?|relax\w*|chill\w*|daydream\w*|zon(?:ed|ing) out|lying|lounging|nap\w*|idle|idling|(?:scroll|brows|surf)\w*|on (?:the|my) phone|watch(?:ing|ed)?|listening to music|at home|tea|doing nothing|curled up)\b")

STATE_KEY = "life.state"
TICK_S = 30.0
CHAT_ACTIVE_S = 240.0  # If chatting within this window, treat as active conversation and delay bedtime
BED_DELAY_MAX_S = 45 * 60  # Maximum bedtime delay while an active conversation is ongoing
MISSED_KEEP = 10  # Max queued messages per chat to catch up on after waking
MISSED_EXPIRE_S = 14 * 3600
CATCHUP_EVERY_S = 600  # How often to check for unanswered messages while awake

_LATER = re.compile(r"(?i)\b(?:stay (?:up|awake)|(?:don'?t|do not|no) (?:go to )?(?:sleep|bed)(?:ing)?(?: yet)?|sleep (?:later|a bit later)|not (?:yet )?(?:sleep|bed)|(?:chat|talk) (?:a (?:bit|little) )?(?:longer|more)|keep me company)\b")
_SOONER = re.compile(r"(?i)\b(?:go(?: to)? (?:to )?(?:sleep|bed)|get some (?:sleep|rest)|time (?:for|to go to) (?:bed|sleep)|sleep (?:early|well|tight)|off to bed|good ?night|g'?night|nighty)\b")
_URGENT = re.compile(r"(?i)\b(?:urgent(?:ly)?|emergency|help me|wake up|asap|right now|something happened|get up)\b")

REACH_PROMPT = (
    "Nobody is writing to you right now; you feel like saying something to {who} yourself (you miss them a little, or you are free and want to chat). "
    "Open casually, the way you usually text, but have a reason: something you saw online that would interest {who}, something funny or annoying that happened at work, "
    "something {who} said would be decided today (an exam, a checkup...). "
    "Just asking “what are you doing / have you eaten / done yet”, or just saying what you are doing (by the river, eating, on your phone), is no reason, so do not send that. "
    "If you already asked about something in the last day or two (is the injury better, how is the homework going) and they answered, do not ask the same thing again. "
    "One or two sentences, not formal, not a report. Do not repeat what was just said, and do not make up experiences. "
    "If there is no reason and you have nothing to say, output only: (skip)"
)
REACH_TASK_PROMPT = (
    "{owner} asked you to contact {who}: {task}. "
    "You are writing to {who} now. Keep it natural, the way you usually text, one or two sentences, not formal, without “$OWNER told me to write to you”, not a report; do not repeat what was just said, "
    "and do not make up experiences. You were asked to do this, so the point must actually be said (if it is an apology, really apologise; if it is comfort, really comfort them); saying hello is not enough."
)
NIGHT_PROMPT = "You are sleepy and about to go to bed, and want to tell {who} before you do. Just one casual sentence, worded differently every time."
MORNING_PROMPT = "You just woke up and want to say hi to {who}. Just one casual sentence, not the same every time, and do not make up dreams or experiences."
MISSED_NOTE = (
    "[Reply timing] These messages came while you were asleep and you only see them now, just after waking up. "
    "Answer naturally, the way people do after waking up: no need to go through them one by one or to apologise for not answering. "
    "Look at when they were sent: if it was last night, treat it as last night (“what was up last night”), not as something they just said."
)


class Speaker(Protocol):
    """Two callbacks provided by the reply pipeline."""

    async def speak(self, chat: ChatRef, who: str, instruction: str) -> bool: ...

    async def reply_missed(self, rows: list[dict], note: str) -> bool: ...


@dataclass
class LifeState:
    night: str = ""  # Date key for this night (based on bedtime date)
    bed: float = 0.0  # Planned bedtime (timestamp)
    wake: float = 0.0  # Planned wake-up time
    asleep: bool = False
    woken_until: float = 0.0  # Woken during sleep: stay awake until this timestamp
    woke_at: float = 0.0  # Timestamp of last wake-up
    owner_pings: list = field(default_factory=list)  # Timestamps of owner messages received while asleep, to detect rapid pings
    missed: dict = field(default_factory=dict)  # Missed messages while asleep: chat_id -> queued rows
    reach_day: str = ""
    reach_count: int = 0
    reach_checked: float = 0.0
    reach_backoff: float = 0.0
    reach_missed_offline: bool = False  # Flag for proactive outreach missed while offline; retry immediately on reconnect
    swept: float = 0.0
    # Casual web browsing during free time
    browse_day: str = ""
    browse_count: int = 0
    browse_at: float = 0.0
    seen: list = field(default_factory=list)  # Recently searched queries (to avoid repeating the same topics)
    seen_note: str = ""  # Most recent thing read online (a short note by the character)
    seen_shared: bool = True  # Whether it has been shared with the owner
    shared_at: float = 0.0  # Timestamp of last proactive share
    shared_day: str = ""
    shared_count: int = 0
    woke_by_someone: bool = False  # Whether this wake-up happened directly from being woken up
    reading: dict = field(default_factory=dict)  # Currently browsing: {query, note, start, until}; finishes when until is reached


class LifeService:
    def __init__(
        self,
        *,
        state: Any,  # StateRepo
        clock: Clock,
        config: LifeConfig,
        emotion: Any,  # EmotionService
        memory: Any = None,  # Optional MemoryService
        owner_ids: dict[str, str],
        owner_title: str,
        timezone: str = "UTC",
        rng: random.Random | None = None,
        planner: Any = None,  # Optional DayPlanner (omits daily routine if None)
        web: Any = None,  # Optional WebService (disables idle web browsing if None)
        growth: Any = None,  # Optional life.growth.Growth for character growth
        daily: tuple = (),  # Daily jobs: each implements async daily(local_dt) and manages its own once-per-day guard
    ) -> None:
        self._caught_up_at = 0.0  # Last check time for unanswered messages (runs on first tick after startup)
        self._growth = growth
        self._daily = tuple(daily)
        self._planner = planner
        self._web = web
        self._state = state
        self._clock = clock
        self._cfg = config
        self._emotion = emotion
        self._memory = memory
        self._owner_ids = {p: i for p, i in owner_ids.items() if i}
        self._owner_title = owner_title or "the owner"
        self._tz = ZoneInfo(timezone)
        self._rng = rng or random.Random()
        self._speaker: Speaker | None = None
        self.st = LifeState()
        self._loaded = False
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
    def bind(self, speaker: Speaker) -> None:
        self._speaker = speaker

    # ------------------------------------------------------------------ Basics
    def _now(self) -> float:
        return self._clock.utcnow().timestamp()

    def _local(self, ts: float) -> datetime:
        return datetime.fromtimestamp(ts, self._tz)

    def _is_owner_private(self, msg: InboundMessage) -> bool:
        return (msg.chat.chat_type == "private" and bool(msg.sender_id)
                and self._owner_ids.get(msg.chat.platform) == msg.sender_id)

    async def _load(self) -> None:
        if self._loaded:
            return
        data = await self._state.get(STATE_KEY)
        if isinstance(data, dict):
            known = {k: v for k, v in data.items() if k in LifeState.__dataclass_fields__}
            self.st = LifeState(**known)
        self._loaded = True

    async def _save(self) -> None:
        await self._state.set(STATE_KEY, asdict(self.st), self._clock.utcnow())

    def _at(self, day: datetime, hhmm: str) -> datetime:
        h, m = (int(x) for x in hhmm.split(":"))
        return day.replace(hour=h, minute=m, second=0, microsecond=0)

    def _night_of(self, now: float) -> datetime:
        """Which night the current time belongs to: before 12:00 PM counts as the previous night."""
        local = self._local(now)
        day = local.replace(hour=0, minute=0, second=0, microsecond=0)
        return day - timedelta(days=1) if local.hour < 12 else day

    def _bed_bounds(self, night: datetime) -> tuple[float, float]:
        early = self._at(night, self._cfg.bedtime_earliest)
        late = self._at(night, self._cfg.bedtime_latest)
        if late <= early:
            late += timedelta(days=1)
        return early.timestamp(), late.timestamp()

    async def _plan(self, now: float) -> bool:
        """Schedule tonight's sleep/wake times if needed. Deterministic per date so restarts keep the same schedule."""
        night = self._night_of(now)
        name = f"{night:%Y-%m-%d}"
        if self.st.night == name or self.st.asleep:
            return False
        early, late = self._bed_bounds(night)
        dice = random.Random(f"sleep:{name}")
        bed = early + dice.uniform(0, late - early)
        hours = dice.uniform(self._cfg.sleep_hours_min, max(self._cfg.sleep_hours_min, self._cfg.sleep_hours_max))
        self.st.night, self.st.bed, self.st.wake = name, bed, bed + hours * 3600
        self.st.owner_pings, self.st.woken_until = [], 0.0
        await self._emotion.set_sleep_plan(self.st.bed, self.st.wake)
        log.info("Tonight's schedule night=%s sleep=%s wake=%s", name, f"{self._local(bed):%H:%M}",
                 f"{self._local(self.st.wake):%m-%d %H:%M}")
        return True

    async def _move_bed(self, bed: float, why: str) -> None:
        night = datetime.strptime(self.st.night, "%Y-%m-%d").replace(tzinfo=self._tz)
        hours = self.st.wake - self.st.bed
        latest_wake = self._at(night + timedelta(days=1), "10:30").timestamp()
        self.st.bed = bed
        self.st.wake = max(bed + 6 * 3600, min(bed + hours, latest_wake))
        await self._emotion.set_sleep_plan(self.st.bed, self.st.wake)
        log.info("Bedtime adjusted (%s) sleep=%s wake=%s", why, f"{self._local(bed):%H:%M}",
                 f"{self._local(self.st.wake):%H:%M}")

    # ------------------------------------------------------------------ For reply pipeline
    @property
    def awake(self) -> bool:
        return not self.st.asleep or self._now() < self.st.woken_until

    def busy(self) -> str:
        """Reason the character cannot take work tasks now (asleep or busy with a scheduled task); empty if free.
        Idle activities like reading, resting, or zoning out do not count as busy."""
        if not self.awake:  # awake is a property, not a method
            return "asleep"
        if self._planner is None:
            return ""
        try:
            doing = self._planner.doing(self._now())
        except Exception:
            log.exception("Failed to check schedule, treating as free")
            return ""
        return "" if not doing or _LEISURE.search(doing) else doing

    async def gate(self, msg: InboundMessage, count: int, rows: list[dict]) -> str:
        """Whether to handle a turn now: "" normal; "hold" asleep, defer reply; "woken" woken up, reply normally."""
        async with self._lock:
            await self._load()
            now = self._now()
            owner = self._is_owner_private(msg)
            if owner and not self.st.asleep:
                await self._owner_hint(msg.text, now)
            if not self.st.asleep:
                return ""
            if now < self.st.woken_until:
                return "woken"
            if owner:
                window = self._cfg.wake_window_s
                self.st.owner_pings = [t for t in self.st.owner_pings if now - t <= window] + [now] * max(1, count)
                if len(self.st.owner_pings) >= self._cfg.wake_messages or _URGENT.search(msg.text):
                    self.st.owner_pings = []
                    self.st.woken_until = now + self._cfg.back_to_sleep_s
                    self.st.missed.pop(msg.chat.key, None)  # Replying now, no need to wait until wake-up
                    await self._emotion.stay_awake_until(self.st.woken_until)
                    if self.st.wake - now <= self._cfg.wake_early_s:
                        # Close to planned wake time: stay up instead of going back to sleep (next tick runs normal wake-up)
                        log.info("Woken near wake time, getting up early scheduled=%s", f"{self._local(self.st.wake):%H:%M}")
                        self.st.wake, self.st.woke_by_someone = now, True
                    await self._save()
                    log.info("Woken while asleep chat=%s awake_until=%s", msg.chat.key, f"{self._local(self.st.woken_until):%H:%M}")
                    return "woken"
            if msg.mentioned_me and rows:
                kept = self.st.missed.get(msg.chat.key, []) + rows
                self.st.missed[msg.chat.key] = kept[-MISSED_KEEP:]
            await self._save()
            log.info("Asleep, deferring reply chat=%s", msg.chat.key)
            return "hold"

    async def on_replied(self, chat: ChatRef) -> None:
        """Replied during sleep hours: stay awake a few more minutes, then go back to sleep if quiet."""
        async with self._lock:
            now = self._now()
            if self.st.asleep and now < self.st.woken_until:
                self.st.woken_until = now + self._cfg.back_to_sleep_s
                await self._emotion.stay_awake_until(self.st.woken_until)
                await self._save()

    def situation(self, topic: str | None = None) -> str:
        """Sleep state note (only when sleepy, woken, or just awake) and current routine for the prompt.
        topic: the other person's message; when provided, "[Yesterday]" is included only if past events are mentioned."""
        parts = [self._sleep_note()]
        if self._planner is not None:
            yesterday = topic is None or bool(_PAST_TALK.search(topic))
            try:
                parts.append(self._planner.note(self._now(), asleep=self.st.asleep, yesterday=yesterday))
            except Exception:
                log.exception("Failed to build daily routine note, skipping")
        if not self.st.asleep:
            parts.append(self._reading_note())
        return "\n".join(x for x in parts if x)

    def growth_note(self, topic: str) -> str:
        """Growth items relevant to the other person's message, or empty if none match. Not called for proactive messages."""
        if self._growth is None or not topic.strip():
            return ""
        try:
            return self._growth.note(datetime.fromtimestamp(self._now(), self._tz), topic=topic)
        except Exception:
            log.exception("Growth notes failed; skipping for this turn")
            return ""

    def _sleep_note(self) -> str:
        st, now = self.st, self._now()
        if not st.night:
            return ""
        if st.asleep:
            if now < st.woken_until:
                return "[Routine] This is your sleeping time. You were asleep, the message woke you up and you are still drowsy. Once you have answered and there is nothing else, go back to sleep."
            return ""
        if st.woke_at and 0 <= now - st.woke_at < 30 * 60:
            return "[Routine] You woke up not long ago."
        if st.bed - 40 * 60 <= now < st.wake:
            return (f"[Routine] It is almost bedtime (you plan to go to bed around {self._local(st.bed):%H:%M} tonight) and you are a bit sleepy. "
                    "When the chat has run its course you can say you are going to bed.")
        return ""

    async def _owner_hint(self, text: str, now: float) -> None:
        """Owner asked the character to sleep earlier or later: adjust tonight's bedtime."""
        st = self.st
        if not st.night or now >= st.wake:
            return
        night = datetime.strptime(st.night, "%Y-%m-%d").replace(tzinfo=self._tz)
        early, _ = self._bed_bounds(night)
        if now < early - 3 * 3600:
            return  # Ignore "goodnight" or "stay awake" said in broad daylight
        if _LATER.search(text):
            limit = self._at(night + timedelta(days=1), "02:30").timestamp()
            bed = min(max(st.bed, now) + 45 * 60, max(limit, st.bed))
            if bed > st.bed:
                await self._move_bed(bed, "$OWNER asked to stay up later")
                await self._save()
        elif _SOONER.search(text) and now >= early - 90 * 60 and st.bed > now + 8 * 60:
            await self._move_bed(now + 8 * 60, "$OWNER said to go to bed early")
            await self._save()

    # ------------------------------------------------------------------ Scheduler
    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def load(self) -> None:
        """Load persisted sleep state without starting the tick loop (backfill needs to know sleep state first;
        the rhythm loop starts after backfill finishes)."""
        async with self._lock:
            await self._load()

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        # Uses real asyncio.sleep rather than clock.sleep: this is a scheduler tick, not character timing;
        # tests call tick() directly instead of starting this loop.
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Life rhythm tick failed (chat unaffected)")
            await asyncio.sleep(TICK_S)

    async def tick(self) -> None:
        todo: list = []
        async with self._lock:
            await self._load()
            now = self._now()
            snap = await self._emotion.snapshot()
            changed = await self._plan(now)
            st = self.st
            if st.asleep:
                if now >= st.wake:
                    st.asleep, st.woken_until, st.woke_at, st.owner_pings = False, 0.0, now, []
                    missed, st.missed = st.missed, {}
                    changed = True
                    log.info("Woke up missed=%d", len(missed))
                    todo.append(self._after_wake(missed))
                elif st.woken_until and now >= st.woken_until:
                    st.woken_until, changed = 0.0, True
                    log.info("No new messages, going back to sleep")
            else:
                local = self._local(now)
                if snap["energy"] < 0.15 and now < st.bed and (local.hour >= 21 or local.hour < 5):
                    await self._move_bed(now, "too tired to stay up")
                    changed = True
                if st.bed <= now < st.wake:
                    chatting = now - snap["last_interaction_at"] < CHAT_ACTIVE_S
                    if not chatting or now >= st.bed + BED_DELAY_MAX_S:
                        todo.append(self._go_to_sleep(chatting))
                elif self._cfg.proactive and now - st.reach_checked >= self._cfg.proactive_check_minutes * 60:
                    st.reach_checked, changed = now, True
                    todo.append(self._maybe_reach())
                if self._should_browse(now, local, snap):
                    st.browse_at, changed = now, True
                    todo.append(self._browse())
            if st.reading and now >= float(st.reading.get("until", 0)):
                todo.append(self._finish_reading())
            if changed:
                await self._save()
        if self._planner is not None and not self.st.asleep and self.st.night:
            try:  # Calls the model at most once per day; runs before speaking so proactive messages know the current routine
                await self._planner.ensure(self._now(), self.st.woke_at or self.st.wake - 86400, self.st.bed)
            except Exception:
                log.exception("Failed to plan today's routine (chat unaffected)")
        if self._growth is not None and not self.st.asleep:
            await self._growth.daily(datetime.fromtimestamp(self._now(), self._tz))  # Runs once per day; errors are caught per job
        if not self.st.asleep:
            for job in self._daily:
                try:
                    await job.daily(datetime.fromtimestamp(self._now(), self._tz))
                except Exception:
                    log.exception("Daily job failed (chat unaffected) job=%s", type(job).__name__)
        # Unanswered messages (disconnects, restarts): check every 10 min while awake and let the character decide whether to reply
        if (not self.st.asleep and self._speaker is not None and hasattr(self._speaker, "catch_up")
                and self._now() - self._caught_up_at >= CATCHUP_EVERY_S):
            self._caught_up_at = self._now()
            todo.append(self._catch_up())
        for job in todo:  # Run speaking actions outside the lock to avoid blocking normal replies
            await job
        await self._sweep()

    async def _sweep(self) -> None:
        if self._memory is None or self._now() - self.st.swept < 300:
            return
        self.st.swept = self._now()
        try:
            await self._memory.sweep()
        except Exception:
            log.exception("Memory consolidation sweep failed (chat unaffected)")

    def _owner_chats(self) -> list[ChatRef]:
        return [ChatRef(p, "private", i) for p, i in self._owner_ids.items()]

    async def _go_to_sleep(self, mid_chat: bool) -> None:
        now = self._now()
        said = False
        # Only say goodnight on normal bedtime; skip when resuming sleep after a late-night restart
        if self._speaker is not None and now < self.st.bed + BED_DELAY_MAX_S + 600:
            for chat in self._owner_chats():
                _, _, hours = await self._emotion.reach(chat.platform, chat.chat_id)
                # Say goodnight only if it chatted with the owner tonight; always say it if falling asleep mid-chat
                if hours <= 3 and (mid_chat or self._rng.random() < self._cfg.goodnight_chance):
                    said = await self._say(chat, NIGHT_PROMPT) or said
        async with self._lock:
            self.st.asleep, self.st.woken_until, self.st.owner_pings = True, 0.0, []
            await self._save()
        log.info("Went to sleep goodnight=%s planned_wake=%s", said, f"{self._local(self.st.wake):%m-%d %H:%M}")

    async def _after_wake(self, missed: dict) -> None:
        if self._speaker is None:
            return
        now = self._now()
        owner_keys = {c.key for c in self._owner_chats()}
        fresh = {k: rows for k, rows in missed.items()
                 if rows and now - float(rows[-1].get("received_at", 0)) <= MISSED_EXPIRE_S}
        early = self.st.woke_by_someone
        self.st.woke_by_someone = False
        if not early and not (owner_keys & set(fresh)) and self._rng.random() < self._cfg.morning_chance:
            for chat in self._owner_chats():
                await self._say(chat, MORNING_PROMPT)
        # Reply to the owner first, then others one by one with short pauses
        for key in sorted(fresh, key=lambda k: k not in owner_keys)[:6]:
            await self._clock.sleep(self._rng.uniform(15, 60))
            try:
                await self._speaker.reply_missed(fresh[key], MISSED_NOTE)
            except Exception:
                log.exception("Wake-up catch-up reply failed chat=%s", key)

    async def _catch_up(self) -> None:
        try:
            await self._speaker.catch_up()
        except Exception:
            log.exception("Catch-up for unanswered messages failed (chat unaffected)")

    async def _say(self, chat: ChatRef, template: str) -> bool:
        try:
            return await self._speaker.speak(chat, f"your {self._owner_title}", template.format(who=self._owner_title))
        except Exception:
            log.exception("Proactive message failed chat=%s", chat.key)
            return False

    # ------------------------------------------------------------------ Idle web browsing
    def _should_browse(self, now: float, local: datetime, snap: dict) -> bool:
        st, cfg = self.st, self._cfg
        if self._web is None or not cfg.browse:
            return False
        today = f"{local:%Y-%m-%d}"
        if st.browse_day != today:
            st.browse_day, st.browse_count = today, 0
        return (st.browse_count < cfg.browse_per_day
                and 9 <= local.hour < 23 and now < st.bed - 1800 and now - st.woke_at > 1800
                and now - snap["last_interaction_at"] > cfg.browse_idle_minutes * 60
                and now - st.browse_at >= cfg.browse_gap_hours * 3600)

    async def _browse(self) -> None:
        """Browse something online based on routine and interests and note it down; may casually share with the owner later."""
        profile = self._planner.profile() if self._planner is not None else ""
        if self._cfg.browse_takes_time and self.st.reading:
            return  # Still reading something else
        plan = self._planner.note(self._now()) if self._planner is not None else ""
        try:
            query, note = await self._web.browse(profile=profile, plan=plan, seen=list(self.st.seen))
        except Exception:
            log.exception("Idle web browsing failed (chat unaffected)")
            return
        async with self._lock:
            if query:
                self.st.seen = (list(self.st.seen) + [query])[-10:]
            if note:
                self.st.browse_count += 1
                if self._cfg.browse_takes_time:  # Takes time to finish reading; recorded when done (_finish_reading)
                    lo, hi = (list(self._cfg.browse_read_minutes) + [15.0, 35.0])[:2]
                    now = self._now()
                    self.st.reading = {"query": query, "note": note, "start": now,
                                       "until": now + self._rng.uniform(lo, max(lo, hi)) * 60}
                    note = ""
                else:
                    self.st.seen_note, self.st.seen_shared = note, False
            await self._save()
        if note and self._memory is not None:
            try:
                await self._memory.remember_seen(note, query)
            except Exception:
                log.exception("Failed to record browsing note")

    # ------------------------------------------------------------------ Browsing takes time
    async def _finish_reading(self) -> None:
        st = self.st
        r, st.reading = st.reading, {}
        note, query = str(r.get("note") or ""), str(r.get("query") or "")
        async with self._lock:
            if note:
                st.seen_note, st.seen_shared = note, False
            await self._save()
        if note and self._memory is not None:
            try:
                await self._memory.remember_seen(note, query)
            except Exception:
                log.exception("Failed to record browsing note")

    def _reading_note(self) -> str:
        """Prompt note: what the character is currently reading online (not finished yet, outcome unknown)."""
        r, now = self.st.reading, self._now()
        if not (self._cfg.browse_takes_time and r and now < float(r.get("until", 0))):
            return ""
        return f"[Browsing] You are reading about “{r.get('query', '')}” online right now and have not finished, so do not say yet what you found."

    def bind_rules(self, rules) -> None:
        """Owner standing rules (conversation.rules.OwnerRules): kind=reach entries are tasks to message someone."""
        self._rules = rules

    async def _do_reach_tasks(self) -> None:
        rules = getattr(self, "_rules", None)
        if rules is None or self._speaker is None:
            return
        try:
            tasks = rules.reach_tasks()
        except Exception:
            log.exception("Failed to read reach-out tasks")
            return
        platform = next(iter(self._owner_ids), "console")
        for t in tasks:
            chat = ChatRef(platform, "private", t["to"])
            name = self._emotion.eng.rel(f"{chat.platform}:{chat.chat_id}").name or "them"
            log.info("Running owner-assigned task chat=%s task=%s", chat.key, t["text"])
            try:
                sent = await self._speaker.speak(chat, name, REACH_TASK_PROMPT.format(
                    owner=self._owner_title, who=name, task=t["text"]))
            except Exception:
                log.exception("Failed to run task chat=%s", chat.key)
                continue
            if sent:
                rules.complete(t["id"])
                done = getattr(self._speaker, "note_task_sent", None)  # Log in command history so the owner can be notified when the recipient replies
                if done is not None:
                    try:
                        await done(chat, name, t["text"])
                    except Exception:
                        log.exception("Failed to record command history")
                await self._emotion.note_proactive(chat.platform, chat.chat_id)
                async with self._lock:
                    self.st.reach_count += 1
                    await self._save()
                await self._clock.sleep(self._rng.uniform(5, 20))

    def _speaker_online(self) -> bool:
        return bool(getattr(self._speaker, "transport_online", True))

    async def on_online(self) -> None:
        """Called when transport reconnects.
        If proactive outreach was skipped while offline, clear cooldown to retry on the next tick (within 30s); urge threshold, sleep hours, and daily cap still apply."""
        async with self._lock:
            if not self._loaded:  # Connected right at startup: load persisted state first (the flag is stored in DB)
                await self._load()
            if not self.st.reach_missed_offline:
                return
            self.st.reach_missed_offline = False
            self.st.reach_backoff = self.st.reach_checked = 0.0
            await self._save()
        log.info("Reconnected after missed proactive outreach, retrying on next tick")

    def _share_allowed(self, now: float, today: str) -> bool:
        """Whether it can proactively share something read online: enough cooldown elapsed and under today's share limit."""
        st, cfg = self.st, self._cfg
        if st.shared_day != today:
            st.shared_day, st.shared_count = today, 0
        if cfg.share_max_per_day > 0 and st.shared_count >= cfg.share_max_per_day:
            return False
        return not (cfg.share_min_gap_h > 0 and now - st.shared_at < cfg.share_min_gap_h * 3600)

    def _note_shared(self, now: float, today: str) -> None:
        st = self.st
        if st.shared_day != today:
            st.shared_day, st.shared_count = today, 0
        st.shared_at, st.shared_count = now, st.shared_count + 1

    async def _maybe_reach(self) -> None:
        """Whether to reach out proactively. Urge is computed by the emotion engine (social battery, closeness, missing someone, whether the last message got a reply)."""
        if self._speaker is None:
            return
        st, now = self.st, self._now()
        today = f"{self._local(now):%Y-%m-%d}"
        if st.reach_day != today:
            st.reach_day, st.reach_count = today, 0
        if st.bed - 30 * 60 <= now < st.wake or now - st.woke_at < 30 * 60 or self._local(now).hour < 8:
            return
        await self._do_reach_tasks()  # Owner-assigned reach-out tasks take priority, bypassing urge score and daily limits
        if st.reach_count >= self._cfg.proactive_max_per_day or now < st.reach_backoff:
            return
        # Skip proactive outreach while transport is disconnected since messages cannot be sent
        # Do not call the model or back off while offline; mark it to retry immediately on reconnect (on_online)
        if not self._speaker_online():
            if not st.reach_missed_offline:
                log.info("Ready to reach out, but transport is disconnected; waiting for reconnect")
            async with self._lock:
                st.reach_missed_offline = True
                await self._save()
            return
        targets = [(c, f"your {self._owner_title}", self._owner_title, 0.0) for c in self._owner_chats()]
        platform = next(iter(self._owner_ids), "console")
        owners = {c.chat_id for c, *_ in targets}
        # Owner-designated contacts get proactive_target_boost so the character reaches out even if not close
        targets += [(ChatRef(platform, "private", t), "", "", self._cfg.proactive_target_boost)
                    for t in dict.fromkeys(self._cfg.proactive_targets) if t not in owners]
        rules = getattr(self, "_rules", None)
        for chat, who, name, boost in targets:
            if rules is not None and rules.muted(chat.chat_id):
                continue  # Do not proactively contact muted users
            score, ok, hours = await self._emotion.reach(chat.platform, chat.chat_id, boost)
            if not ok:
                continue
            if not name:
                name = self._emotion.eng.rel(f"{chat.platform}:{chat.chat_id}").name or "them"
                who = name
            log.info("Proactive outreach triggered chat=%s score=%.2f since_last=%.1fh", chat.key, score, hours)
            instruction = REACH_PROMPT.format(who=name)
            share = bool(boost == 0.0 and st.seen_note and not st.seen_shared)  # When messaging the owner, may casually share something recently read online
            share_ok = self._share_allowed(now, today)
            if share and share_ok:
                instruction += f"\nYou saw this online today: {st.seen_note}. If you feel like it, mention it to {name} in passing; if not, leave it."
            elif boost == 0.0 and not share_ok:
                share = False
                # Avoid frequent sharing: do not use browsed videos/pages as a pretext or send links this time
                instruction += (f"\nDo not share web pages with {name} this time, do not mention anything you saw online and do not send links "
                                f"(you shared something just recently, and doing it too often is annoying); if you find no other reason, answer (skip).")
            sent = False
            try:
                sent = await self._speaker.speak(chat, who, instruction)
            except Exception:
                log.exception("Proactive outreach failed chat=%s", chat.key)
            async with self._lock:
                if sent:
                    if share:
                        st.seen_shared = True
                        self._note_shared(now, today)  # If given a chance to share and it spoke, count as shared to avoid over-sharing
                    st.reach_count += 1
                    await self._emotion.note_proactive(chat.platform, chat.chat_id)
                elif not self._speaker_online():  # Disconnected mid-attempt: do not treat as having nothing to say; retry on reconnect
                    st.reach_missed_offline = True
                else:
                    st.reach_backoff = now + 45 * 60  # Nothing to say right now; try again later
                await self._save()
            return
