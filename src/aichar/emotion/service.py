"""Emotion service: wires engine.Engine into the reply pipeline.

Handles time advancement, event generation, and translating engine decisions into reply guidance.

Modes:
  off     disabled
  observe compute and log as usual without affecting replies (for tuning and validation)
  on      inject results into the prompt to shape replies"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from aichar.conversation.advisor import Advice
from aichar.core.clock import Clock
from aichar.core.events import InboundMessage
from aichar.llm_router import AllModelsFailed, ChatMessage, LLMRouter

from . import appraise
from .engine import REACH_COOLDOWN, REACH_THRESHOLD, Engine, Event, Msg, Relationship

log = logging.getLogger(__name__)

TASK_APPRAISE = "emotion_appraise"
# Simple 'close/stranger' labels don't differentiate tone enough,
# so spell out concrete speaking styles with clear contrast across closeness tiers
REL_STYLE = {
    "owner": ("[How your relationship shows] This is $OWNER, the person closest to you, and with them you are most at ease: talk casually and bluntly, "
              "you can be needy, whine, refuse to admit things, tease them and complain to them; you tell them about little things and how you feel and ask what they are up to. "
              "If they criticise you, you are hurt and sulk a little, but it passes quickly. No polite phrases, and none of the reserve you have with others."),
    "close": ("[How your relationship shows] A close friend: talk casually, joke and tease each other, tell them about yourself now and then; "
              "you remember what is going on with them and ask about it. No formalities."),
    "familiar": ("[How your relationship shows] You know each other fairly well but are not close yet: friendly and natural, fine to joke along, but not needy or clingy; "
                 "say little about private matters and use no pet names."),
    "acquaint": ("[How your relationship shows] You have met but are not close: a bit more polite and brief, answer what they ask, but do not bring up private matters, "
                 "make edgy jokes, act cute or use pet names; clearly more reserved than with $OWNER."),
    "stranger": ("[How your relationship shows] You just met: a little reserved, polite answers, do not keep the topic going, nothing private, "
                 "no jokes at their expense; clearly more distant than with people you know."),
}


def rel_style(is_owner: bool, closeness: float, familiarity: float) -> str:
    if is_owner:
        return REL_STYLE["owner"]
    if closeness >= 0.6:
        return REL_STYLE["close"]
    if closeness >= 0.35:
        return REL_STYLE["familiar"]
    return REL_STYLE["acquaint"] if familiarity >= 0.15 else REL_STYLE["stranger"]
NEUTRAL_BELOW = 0.15  # Desirability threshold below which messages count as mundane rather than events
# Initial owner relationship: high familiarity, affinity, and trust
OWNER_INITIAL = dict(familiarity=0.85, affinity=0.70, trust=0.80)


def person_id(platform: str, sender_id: str) -> str:
    return f"{platform}:{sender_id}"


class EmotionService:
    def __init__(
        self,
        *,
        db_path: str,
        clock: Clock,
        owner_ids: dict[str, str],
        owner_name: str,
        router: LLMRouter | None,
        mode: str = "on",
        llm_appraisal: bool = True,
        appraise_all: bool = False,
    ) -> None:
        self._clock = clock
        self._router = router
        self._mode = mode
        self._llm_appraisal = llm_appraisal
        self._appraise_all = appraise_all
        self._tease: set[str] = set()  # Peers detected as joking/teasing this turn (cleared after use)
        # Single engine shared across sessions: serialize state updates without holding the lock across model HTTP calls
        self._lock = asyncio.Lock()
        self._owner_pids = {person_id(p, i) for p, i in owner_ids.items() if i}
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        now = self._now()
        self.eng = Engine(db_path, now=now)
        gap = now - self.eng.core.updated_at
        self.eng.advance(now)  # Apply decay and recovery accumulated during downtime in one pass without model calls
        if gap > 86400:
            # Avoid rushing to contact people right after a long downtime restart
            self.eng.core.social_need = min(self.eng.core.social_need, 0.5)
        for pid in self._owner_pids:
            if pid not in self.eng.rels:  # First run: seed the owner's initial relationship
                self.eng.rels[pid] = Relationship(pid, owner_name, "owner", **OWNER_INITIAL)
            self.eng.rels[pid].name = owner_name  # Keep owner display name synced with the persona config
        self.eng.save()
        log.info("Emotion engine loaded mode=%s downtime=%.1fh relations=%d", mode, gap / 3600, len(self.eng.rels))

    def _now(self) -> float:
        return self._clock.utcnow().timestamp()

    async def assess(self, msg: InboundMessage, context: str = "") -> Advice:
        pid = person_id(msg.chat.platform, msg.sender_id)
        async with self._lock:
            rel = self.eng.rel(pid)
            if pid not in self._owner_pids and msg.sender_name:
                rel.name = msg.sender_name  # Owner uses fixed title; others follow their latest nickname
        event = await self._appraise(msg.text, pid, msg.mentioned_me, context)
        async with self._lock:
            return self._assess_event(msg, pid, event)

    def _assess_event(self, msg: InboundMessage, pid: str, event: Event | None) -> Advice:
        # Capture timestamp after the network appraisal finishes so concurrent sessions don't apply events to stale times
        now = self._now()
        text = msg.text
        directed = msg.mentioned_me
        private = msg.chat.chat_type == "private"

        # apply_event returns None if the event is too weak or low-confidence to trigger an emotion
        fresh = event is not None and self.eng.apply_event(event, now) is not None

        m = Msg(
            pid,
            interest=max((w for tp, w in self.eng.interests.items() if tp in text), default=0.3),
            need=0.8 if appraise.HELP.search(text) else 0.2,
            directed=directed,
            private=private,
            asks_mood=bool(appraise.ASK_MOOD.search(text)),
        )
        dec = self.eng.decide(m, now, session=msg.chat.key, fresh_event=fresh)
        summary = self.eng.summary(m, dec, now)
        rel = self.eng.rel(pid)
        summary = "\n".join(x for x in (summary, rel_style(pid in self._owner_pids, rel.closeness, rel.familiarity)) if x)
        self.eng.save()

        c = self.eng.core
        log.info(
            "Emotion decision person=%s event=%s tier=%d score=%.2f reason=%s defer=%s energy=%.2f social=%.2f mode=%s",
            pid, f"{event.type}/{event.judged_by}" if event else "-", dec.tier, dec.score, dec.reason,
            dec.defer, c.energy, c.social_need, c.mode,
        )
        if self._mode != "on":
            return Advice(reply=directed)  # Observe mode: don't alter prompts; don't interject when unmentioned
        if pid in self._tease or (event is not None and event.type == "tease"):
            # Inform the character this turn if the message was detected as joking/teasing
            self._tease.discard(pid)
            summary = "\n".join(x for x in (summary, "[This looks like a joke or teasing] Play along, tease back or just laugh; do not take it seriously.") if x)
        return Advice(reply=dec.tier >= 1, situation=summary, defer_s=120.0 if dec.defer else 0.0)

    async def after_reply(self, msg: InboundMessage, reply_text: str) -> None:
        if not reply_text.strip():
            return
        async with self._lock:
            now = self._now()
            pid = person_id(msg.chat.platform, msg.sender_id)
            # Charge cost and add familiarity only on completed outbound turns; skip on failure, (skip), or deferred turns
            chars = len(msg.text) + len(reply_text)
            tension = self.eng.rel(pid).tension_now(now)
            intensity = min(1.5, 0.75 + min(0.5, chars / 400) + 0.25 * tension)
            # Keep per-turn energy cost light so an evening of chatting doesn't exhaust the character
            effort = 0.0006 + min(0.0012, chars / 250000)
            self.eng.note_interaction(pid, now, effort=effort, intensity=intensity)
            self.eng.save()

    async def _appraise(self, text: str, pid: str, directed: bool, context: str = "") -> Event | None:
        if not directed or len(text) < 2:
            return None
        hits = appraise.lexicon_hits(text)
        rel = self.eng.rel(pid)
        name = rel.name or "them"
        if not hits:
            if self._appraise_all:  # Appraise every message with the model since the narrow lexicon misses most subtle cues
                event = await self._appraise_with_model(text, pid, rel, name, context)
                if event is not None and event.type == "tease":
                    self._tease.add(pid)  # Jokes often have near-zero desirability and get filtered out below, but still flag the joking tone
                # Filter out mundane messages (near-zero desirability) from event logging and habituation,
                # otherwise casual chatter ('ok', 'wyd') inflates repetition counts and numbs genuine care
                if event is not None and abs(event.ap.desirability) < NEUTRAL_BELOW and not event.ap.boundary:
                    return None
                return event
            return None  # No emotional cue: emit no event
        clear = appraise.is_clear(text, hits)
        if not appraise.needs_model(text, hits, rel.closeness):
            return appraise.rule_event(text, hits, pid, name)  # Clear lexicon hit: score directly with rules

        event = await self._appraise_with_model(text, pid, rel, name, context)
        if event is not None and event.type == "tease":
            self._tease.add(pid)
        if event is None and clear:
            # Model was only used to refine a rule-eligible hit; fall back to rules on failure
            return appraise.rule_event(text, hits, pid, name)
        return event  # Ambiguous message with no model result: prefer no reaction

    async def _appraise_with_model(self, text: str, pid: str, rel, name: str, context: str = "") -> Event | None:
        if not (self._llm_appraisal and self._router and self._router.has_route(TASK_APPRAISE)):
            return None
        prompt = appraise.APPRAISE_PROMPT.format(
            who=f"{rel.role}, closeness {rel.closeness:.1f}", text=text[:900], name=name,
            context=context or "(nothing)",
        )
        try:
            result = await self._router.complete(TASK_APPRAISE, [ChatMessage("user", prompt)])
        except AllModelsFailed as e:
            log.warning("Event appraisal call failed: %s", e)
            return None
        return appraise.parse_model_appraisal(result.text, pid, name)

    def recent_feelings(self, since_ts: float, limit: int = 20) -> list[str]:
        """Recent events that triggered emotions, one per line (e.g. 'happy: the owner won first place'). Read-only."""
        rows = self.eng.db.execute(
            "SELECT summary, desirability FROM events WHERE applied=1 AND ts>? AND ABS(desirability)>=0.3 "
            "ORDER BY ts DESC LIMIT ?", (since_ts, limit)).fetchall()
        return [f"{'happy' if d > 0 else 'upset'}: {s}" for s, d in rows if s]

    # ---- Interface for the life-rhythm module (sleep schedule, proactive outreach) ----
    async def snapshot(self) -> dict:
        """Settle state to now, persist it, and return key metrics without calling the model."""
        async with self._lock:
            now = self._now()
            self.eng.advance(now)
            self.eng.save()
            c = self.eng.core
            last = max((r.last_interaction_at for r in self.eng.rels.values()), default=0.0)
            return {"energy": c.energy, "social_need": c.social_need, "mode": c.mode,
                    "sleep_debt": c.sleep_debt, "last_interaction_at": last}

    async def set_sleep_plan(self, start: float, end: float) -> None:
        async with self._lock:
            self.eng.set_sleep_plan(start, end, self._now())
            self.eng.save()

    async def stay_awake_until(self, ts: float) -> None:
        """Woken during sleep window: stay awake until ts."""
        async with self._lock:
            self.eng.advance(self._now())
            self.eng.core.awake_until = max(self.eng.core.awake_until, ts)
            self.eng.save()

    async def reach(self, platform: str, account: str, boost: float = 0.0) -> tuple[float, bool, float]:
        """Return outreach decision for a person: (urge_score, should_reach, hours_since_last_chat).
        boost: extra urge added for owner-selected peers on top of the engine score;
        threshold, per-person cooldown, solitude mode, and sleep checks still apply as usual."""
        async with self._lock:
            now = self._now()
            pid = person_id(platform, account)
            score, ok = self.eng.reach_score(pid, now, self.eng.share_urge(now))
            if boost:
                rel = self.eng.rel(pid)
                score = round(score + boost, 3)
                ok = (score >= REACH_THRESHOLD and now - rel.last_proactive_at >= REACH_COOLDOWN
                      and self.eng.core.mode == "normal" and not self.eng.sleep_time(now))
            return score, ok, (now - self.eng.rel(pid).last_interaction_at) / 3600

    def people(self, platform: str) -> list[tuple[str, str]]:
        """Known contacts as [(user_id, name)], excluding the owner; used to resolve names when asked to contact someone."""
        pre = f"{platform}:"
        return [(pid[len(pre):], r.name) for pid, r in self.eng.rels.items()
                if pid.startswith(pre) and r.name and r.role != "owner"]

    async def note_work(self, effort: float) -> float:
        """Deduct energy after completing a work task and return the remaining energy."""
        async with self._lock:
            self.eng.advance(self._now())
            self.eng.core.energy = max(0.0, self.eng.core.energy - max(0.0, effort))
            self.eng.save()
            return self.eng.core.energy

    async def note_proactive(self, platform: str, account: str) -> None:
        """Record a proactive outreach attempt; unanswered resets to 0 in note_interaction when they reply."""
        async with self._lock:
            now = self._now()
            rel = self.eng.rel(person_id(platform, account))
            rel.last_proactive_at, rel.unanswered = now, rel.unanswered + 1
            self.eng.core.social_need = max(0.0, self.eng.core.social_need - 0.15)  # Slightly relieve social urge after reaching out
            self.eng.save()

    def close(self) -> None:
        self.eng.save()
        self.eng.db.close()
