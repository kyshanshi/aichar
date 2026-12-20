"""Character emotion engine (pure Python stdlib, no model calls).

Responsibilities:
  Handles pure state math: time decay/recovery, event updates, and mapping state to behavioral guidance.
  Has no network, model, or platform dependencies, making it easy to unit-test and replay."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# ================================================================
# 0. Tunable parameters (centralized here for easy tuning)
# ================================================================

# Personality traits: read-only constants that events never mutate
PERSONALITY = {
    "sociability": 0.35,     # Sociability (low = socially anxious)
    "curiosity": 0.85,       # Curiosity
    "expressiveness": 0.30,  # Emotional expressiveness (low = reserved)
    "tsundere": 0.40,        # Stubbornness / reluctance to admit feelings
    "stability": 0.60,       # Emotional stability (higher = less impact from negative events)
}
BASELINE = (0.15, -0.05, 0.05)   # Mood baseline (Pleasure, Arousal, Dominance): mildly pleasant and quiet by default

HOUR = 3600.0
MOOD_HL_AWAKE = 8 * HOUR     # Half-life for mood returning to baseline while awake
MOOD_HL_SLEEP = 3 * HOUR     # Faster recovery during sleep ("sleeping it off")
OFFSET_HL = 4 * 24 * HOUR    # Baseline shift from major events (4-day half-life)
# Grudge half-life is 12h; after a night's sleep, all grudges drop to 25%
TENSION_HL = 12 * HOUR       # Per-person grudge half-life (12h)
TENSION_AFTER_SLEEP = 0.25   # Fraction of grudge remaining after a sleep window ends
DEPOSIT = 0.30               # 30% of each emotional impulse settles into mood
SIGNIFICANT = 0.70           # Intensity threshold for a major event
MIN_CONFIDENCE = 0.35        # Minimum appraisal confidence; below this, log only without applying
RATE_WINDOW, RATE_CAP = 600, 0.35   # Max mood Pleasure shift allowed within 10 minutes (0.35)

# Charge social cost per completed outbound turn rather than per inbound message
# About 0.010 per turn with a stranger; 10-minute rolling cap shared across all peers
INTERACTION_WINDOW = 10 * 60
# Keep the 10-minute fatigue cap moderate so energy does not drain too fast
# Idle awake rest also slowly recovers energy (see _step)
SOCIAL_COST_CAP, ENERGY_COST_CAP = 0.08, 0.012
AWAKE_DRAIN = 0.022           # Passive hourly energy drain while awake
REST_GAIN, REST_CEIL = 0.04, 0.55   # Idle rest recovery when not chatting: +0.04/hr up to 0.55 (sleep needed beyond that)
REST_AFTER = 90.0             # Idle recovery starts 90 seconds after the last actual interaction
SOCIAL_REST_HL = 15 * 60.0   # Negative social battery recovers halfway in 15 min of rest (does not imply urge to reach out)

_tz = timezone.utc                   # set from settings.timezone at startup
SLEEP_START, SLEEP_END = 1.0, 8.5    # Default sleep window 01:00-08:30

# Emotion templates: label -> (P, A, D, base half-life in seconds)
EMOTIONS = {
    "joy":         (+0.6, +0.3, +0.2, 2.0 * HOUR),   # Happy
    "interest":    (+0.5, +0.6, +0.2, 0.75 * HOUR),  # Excited / curious
    "pride":       (+0.7, +0.3, +0.6, 4.0 * HOUR),   # Accomplished
    "hurt":        (-0.7, -0.3, -0.5, 3.0 * HOUR),   # Disappointed / hurt
    "annoyed":     (-0.5, +0.6, +0.4, 0.67 * HOUR),  # Annoyed
    "embarrassed": (-0.5, +0.3, -0.5, 1.5 * HOUR),   # Frustrated / embarrassed
    "uneasy":      (-0.5, +0.5, -0.6, 2.0 * HOUR),   # Uneasy
}
EMOTION_WORDS = {"joy": "happy", "interest": "excited", "pride": "proud", "hurt": "hurt",
              "annoyed": "a bit annoyed", "embarrassed": "embarrassed", "uneasy": "uneasy"}

# Behavior tier thresholds: engagement score >= threshold enters that tier
TIERS = [(0.58, 4), (0.40, 3), (0.22, 2), (0.08, 1)]   # Threshold for the engaged tier
TIER_GUIDE = {
    4: "Engaged: go into detail, say what you think, ask back",
    3: "Normal: answer normally, medium length",
    2: "Brief: answer the main point only, do not expand",
    1: "Few words: briefly pick up the main point, no forced detail or questions, no need to explain your state",
    0: "No reply: this message does not need an answer",
}
REACH_THRESHOLD = 0.40       # Threshold for proactively reaching out
REACH_COOLDOWN = 2.5 * HOUR  # Minimum cooldown between proactive messages to the same person


def clamp(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def soft_add(x, d):
    """Diminishing push near bounds: when x is already 0.8, +0.3 adds only 0.06."""
    room = (1.0 - x) if d > 0 else (x + 1.0)
    return clamp(x + d * min(1.0, room))


def set_timezone(name: str) -> None:
    """Time zone used for the sleep window."""
    global _tz
    _tz = ZoneInfo(name)


def local_hour(ts):
    t = datetime.fromtimestamp(ts, _tz)
    return t.hour + t.minute / 60 + t.second / 3600


def in_sleep_window(ts):
    return SLEEP_START <= local_hour(ts) < SLEEP_END


# ================================================================
# 1. Data structures
# ================================================================

@dataclass
class Appraisal:
    """Appraisal result for an event; populated by rules or the model, then processed deterministically."""
    desirability: float            # Desirability (-1..1): how good or bad this is for the character
    importance: float              # Importance (0..1)
    agency: str                    # Attribution: "self" / "other" / "world"
    unexpected: float = 0.3        # Unexpectedness (0..1)
    coping: float = 0.6            # Coping potential (0..1, affects negative "world" events only)
    boundary: bool = False         # Whether a boundary was crossed (insult, coercion)
    topics: tuple = ()


@dataclass
class Event:
    type: str                      # praise / criticism / discovery / task_done / ...
    ap: Appraisal
    actor: str | None = None       # Actor person_id, or None for self/environment
    judged_by: str = "rule"        # rule / lexicon / llm
    confidence: float = 0.9
    summary: str = ""


@dataclass
class Episode:
    """A discrete emotion episode with a label and cause that decays by half-life over time."""
    label: str
    intensity0: float
    created_at: float
    half_life: float
    source: str | None = None
    cause: str = ""
    id: int | None = None

    def intensity(self, now):
        return self.intensity0 * 0.5 ** (max(0.0, now - self.created_at) / self.half_life)


@dataclass
class Relationship:
    person_id: str
    name: str = ""
    role: str = "stranger"         # owner / friend / acquaintance / stranger
    familiarity: float = 0.0       # Familiarity (0..1): how long known and how much chatted
    affinity: float = 0.0          # Affinity (-1..1): overall warmth from interactions
    trust: float = 0.3             # Trust (0..1)
    tension: float = 0.0           # Grudge (0..1): lingering recent friction
    tension_at: float = 0.0
    interaction_count: int = 0
    last_interaction_at: float = 0.0
    last_proactive_at: float = 0.0
    unanswered: int = 0            # Consecutive unanswered proactive messages to this person

    @property
    def closeness(self):
        """Composite closeness: requires both familiarity and positive affinity."""
        return clamp(self.familiarity * (0.5 + 0.5 * self.affinity), 0.0, 1.0)

    def tension_now(self, now):
        return self.tension * 0.5 ** (max(0.0, now - self.tension_at) / TENSION_HL)


@dataclass
class Core:
    """Singleton global state row."""
    mood: list = field(default_factory=lambda: list(BASELINE))   # Mood PAD
    offset: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # Baseline shift left by major events
    energy: float = 0.8            # Energy (0..1)
    social_need: float = 0.0       # Social battery (-1..1): negative = wants solitude, positive = wants company
    sleep_debt: float = 0.0        # Sleep debt (0..1)
    momentum: float = 0.0          # Momentum of current activity (0..1)
    activity: str = "idle"
    awake_until: float = 0.0       # Stay awake until this timestamp when woken during the sleep window
    mode: str = "normal"           # normal / solitude
    mode_since: float = 0.0
    updated_at: float = 0.0        # Timestamp up to which state has been settled


@dataclass
class Msg:
    """Lightweight description of an inbound message, filled by the rule layer."""
    person_id: str
    interest: float = 0.3          # Topic match with character interests (0..1)
    need: float = 0.2              # Sender's urgency or need for help (0..1)
    directed: bool = True          # Whether addressed directly to the character (direct chat or mention)
    private: bool = True
    asks_mood: bool = False        # Whether the sender is asking "what's wrong"


@dataclass
class Decision:
    score: float
    tier: int
    reason: str                    # Primary factor behind the current tier (for the model and logs)
    disclosure: int                # 0 = hide / 1 = hint in tone / 2 = state openly
    stance: list
    parts: dict                    # Per-factor contributions for debugging
    defer: bool = False            # True = defer reply until state recovers


# ================================================================
# 2. Engine
# ================================================================

class Engine:
    def __init__(self, db_path=":memory:", now=0.0):
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.core = Core(updated_at=now, mode_since=now)
        self.rels: dict[str, Relationship] = {}
        self.episodes: list[Episode] = []
        self.interests: dict[str, float] = {}
        self._recent_push: list = []        # [(ts, |dP|)] for rate limiting
        self._interaction_costs: list = []  # [(ts, social, energy)] persisted rolling budget for actual interactions
        self._session_score: dict = {}      # For within-session smoothing
        # Actual sleep windows scheduled by the life module: [(sleep_ts, wake_ts)]
        # Falls back to fixed 01:00-08:30 when no active schedule exists
        self.sleep_plans: list = []
        self._load()

    # ---------- 2.1 Time advancement (lazy settlement) ----------
    def advance(self, now):
        """Settle state from updated_at up to now.

        No background ticker needed: callers invoke this before reading state.
        Advances in chunks of at most 15 minutes using closed-form half-life decay
        so awake/asleep boundary crossings stay accurate."""
        c, t = self.core, self.core.updated_at
        rest_at = max((r.last_interaction_at for r in self.rels.values()), default=0.0) + REST_AFTER
        slept = None  # Whether the character actually slept this night (None = settlement started awake, unknown)
        prev_window = None
        while t < now:
            step = min(900.0, now - t)
            if t < rest_at < t + step:
                step = rest_at - t
            window = self.sleep_time(t)
            asleep = window and t >= c.awake_until
            if prev_window and not window and slept:   # Sleep window just ended with actual sleep: reduce grudges significantly
                for r in self.rels.values():
                    r.tension, r.tension_at = r.tension_now(t) * TENSION_AFTER_SLEEP, t
            if window:
                slept = bool(slept) or asleep
            else:
                slept = None
            prev_window = window
            self._step(step / HOUR, asleep, window, resting=t >= rest_at)
            t += step
        c.updated_at = max(c.updated_at, now)
        self.episodes = [e for e in self.episodes if e.intensity(now) >= 0.05]
        self._update_mode(now)

    def sleep_time(self, ts):
        """Return whether ts falls inside a scheduled sleep window."""
        if self.sleep_plans and ts < self.sleep_plans[-1][1] + 20 * HOUR:
            return any(a <= ts < b for a, b in self.sleep_plans)
        return in_sleep_window(ts)

    def set_sleep_plan(self, start, end, now):
        """Register or update a night's sleep schedule after settling state to now so changes apply forward only."""
        self.advance(now)
        self.sleep_plans = [p for p in self.sleep_plans if p[1] <= start][-3:] + [[start, end]]

    def _step(self, h, asleep, window, resting=False):
        c, P = self.core, PERSONALITY
        # Target = personality baseline + major-event shift - sleep debt drag
        base = [BASELINE[i] + c.offset[i] for i in range(3)]
        base[0] -= 0.25 * c.sleep_debt
        base[1] -= 0.20 * c.sleep_debt
        keep = 0.5 ** (h * HOUR / (MOOD_HL_SLEEP if asleep else MOOD_HL_AWAKE))
        c.mood = [base[i] + (c.mood[i] - base[i]) * keep for i in range(3)]
        c.offset = [o * 0.5 ** (h * HOUR / OFFSET_HL) for o in c.offset]
        if asleep:
            cap = 1.0 - 0.4 * c.sleep_debt
            c.energy = max(c.energy, min(cap, c.energy + 0.13 * h))
            c.sleep_debt = max(0.0, c.sleep_debt - 0.04 * h)   # Sleep debt clears slower than it accumulates
            if c.social_need < 0:
                c.social_need *= 0.5 ** (h * HOUR / SOCIAL_REST_HL)
        else:
            # Quiet rest recovers a bit of energy without replacing sleep or capping already-higher energy
            if resting and c.mode == "solitude":
                c.energy = max(c.energy, min(0.65, c.energy + 0.08 * h))
            elif resting and c.energy < REST_CEIL and not window:
                # Idle solitude slowly recovers energy up to a partial cap
                c.energy = min(REST_CEIL, c.energy + REST_GAIN * h)
            else:
                c.energy = max(0.0, c.energy - AWAKE_DRAIN * h)
            if window:                                   # Awake during scheduled sleep time
                c.sleep_debt = min(1.0, c.sleep_debt + 0.15 * h)
            if c.social_need < 0:
                half_life = SOCIAL_REST_HL if resting else 3 * HOUR
                c.social_need *= 0.5 ** (h * HOUR / half_life)
            else:                                        # Alone for a while: social battery slowly drifts positive
                # Gain ~0.09/hr so the urge to reach out builds within half a day
                c.social_need = min(1.0, c.social_need + (0.055 + 0.10 * P["sociability"]) * h)
        # Exponential decay alone keeps negative social battery approaching 0 without turning positive,
        # so snap near-zero values to 0 to let the urge to reach out build again
        if -0.02 < c.social_need < 0:
            c.social_need = 0.0
        c.momentum *= 0.5 ** (h / 0.5)

    def _update_mode(self, now):
        """Use hysteresis (separate enter/exit thresholds) for solitude mode to prevent boundary oscillation."""
        c = self.core
        if c.mode == "normal" and (c.social_need < -0.60 or c.energy < 0.20):
            c.mode, c.mode_since = "solitude", now
        elif (c.mode == "solitude" and c.social_need > -0.30 and c.energy > 0.35
              and now - c.mode_since >= 20 * 60):
            c.mode, c.mode_since = "normal", now

    # ---------- 2.2 Read current felt state ----------
    def felt(self, now):
        """Current felt state = slow-moving mood + all active emotion episodes."""
        v = list(self.core.mood)
        for e in self.episodes:
            k = e.intensity(now)
            for i in range(3):
                v[i] += EMOTIONS[e.label][i] * k
        return [clamp(x) for x in v]

    def dominant(self, now):
        live = [(e.intensity(now), e) for e in self.episodes]
        return max(live, key=lambda x: x[0]) if live else (0.0, None)

    def rel(self, pid) -> Relationship:
        if pid not in self.rels:
            self.rels[pid] = Relationship(person_id=pid)
        return self.rels[pid]

    # ---------- 2.3 Event -> Emotion ----------
    @staticmethod
    def classify(ap: Appraisal, closeness: float) -> str:
        """Map appraisal to an emotion label using a compact lookup table."""
        if ap.desirability >= 0:
            if ap.agency == "self":
                return "pride"
            if ap.agency == "world":
                return "interest"
            return "joy"
        if ap.agency == "self":
            return "embarrassed"
        if ap.agency == "other":
            # Hurt by a close peer -> disappointed; by a stranger or boundary crossing -> annoyed
            return "hurt" if (closeness >= 0.45 and not ap.boundary) else "annoyed"
        return "uneasy" if ap.coping < 0.5 else "annoyed"

    def apply_event(self, ev: Event, now) -> Episode | None:
        self.advance(now)
        c, ap = self.core, ev.ap
        r = self.rel(ev.actor) if ev.actor else None
        closeness = r.closeness if r else 0.0
        eid = self._log_event(ev, now, applied=ev.confidence >= MIN_CONFIDENCE)
        if ev.confidence < MIN_CONFIDENCE:
            return None

        label = self.classify(ap, closeness)
        # -- Intensity: base on desirability, scaled by remaining factors --
        k = abs(ap.desirability) * (0.5 + 0.5 * ap.importance) * (0.7 + 0.3 * ap.unexpected)
        if ap.agency == "other":
            k *= 0.4 + 0.6 * closeness            # Closer peers carry more emotional weight
        if ap.desirability < 0:
            k *= 1.3 - 0.5 * PERSONALITY["stability"]
        if label == "interest":
            k *= 0.5 + 0.5 * PERSONALITY["curiosity"]
        k *= 0.5 + 0.5 * ev.confidence             # Lower appraisal confidence reduces impact
        k *= 0.6 ** self._recent_same(ev, now)     # Habituation: repeated similar events in a short window have diminishing impact
        k = clamp(k, 0.0, 1.0)
        if k < 0.03:
            return None

        # -- Repair: kindness from someone who hurt the character softens prior disappointment --
        if r and ap.desirability > 0:
            for e in self.episodes:
                if e.source == ev.actor and EMOTIONS[e.label][0] < 0:
                    e.intensity0 *= 1 - 0.6 * k
            r.tension, r.tension_at = r.tension_now(now) * (1 - 0.7 * k), now

        # -- Merge into existing emotion episode or create a new one --
        hl = EMOTIONS[label][3] * (0.6 + 0.8 * k)
        if label == "hurt":
            hl *= 1 + 0.5 * closeness
        old = next((e for e in self.episodes if e.label == label and e.source == ev.actor
                    and now - e.created_at < 30 * 60), None)
        if old:
            cur = old.intensity(now)
            old.intensity0 = 1 - (1 - cur) * (1 - k)     # Saturating blend: 0.5 plus 0.5 yields 0.75
            old.created_at, old.half_life = now, max(old.half_life, hl)
            ep = old
        else:
            ep = Episode(label, k, now, hl, ev.actor, ev.summary)
            self.episodes.append(ep)

        # -- Settle into mood (rate-limited) --
        vec = [EMOTIONS[label][i] * k for i in range(3)]
        self._recent_push = [(t, d) for t, d in self._recent_push if now - t < RATE_WINDOW]
        used = sum(d for _, d in self._recent_push)
        want = abs(DEPOSIT * vec[0])
        scale = 1.0 if want <= 1e-9 else max(0.0, min(1.0, (RATE_CAP - used) / want))
        for i in range(3):
            c.mood[i] = soft_add(c.mood[i], DEPOSIT * vec[i] * scale)
        self._recent_push.append((now, want * scale))

        # -- Relationship: slow variable, nudged in small steps --
        if r:
            # Positive events add 0.06, negative subtract 0.04 (prevents steep drops from one argument)
            r.affinity = clamp(r.affinity + (0.06 if ap.desirability > 0 else 0.04) * ap.desirability * k)
            if ap.desirability < 0:
                r.tension = clamp(r.tension_now(now) + 0.6 * k, 0, 1)
                r.tension_at = now
                if ap.boundary:
                    r.trust = clamp(r.trust - 0.05 * k, 0, 1)

        # -- Major event: leaves a multi-day baseline shift without touching personality --
        if k >= SIGNIFICANT:
            for i in range(3):
                c.offset[i] = clamp(c.offset[i] + 0.10 * vec[i], -0.15, 0.15)
            self.db.execute("UPDATE events SET significant=1 WHERE id=?", (eid,))

        # -- Interests: slowly reinforced only by positive discovery events --
        if label == "interest":
            for tp in ap.topics:
                w = self.interests.get(tp, 0.3)
                self.interests[tp] = min(1.0, w + 0.01 * k * (1 - w))
            c.momentum = clamp(c.momentum + 0.5 * k, 0, 1)

        self._snapshot(now, eid)
        return ep

    def _recent_same(self, ev, now):
        row = self.db.execute(
            "SELECT COUNT(*) FROM events WHERE type=? AND actor_id IS ? AND ts>? AND ts<? AND applied=1",
            (ev.type, ev.actor, now - 1800, now)).fetchone()
        return row[0]

    # ---------- 2.4 Interaction cost (rule-based, run once per completed reply turn) ----------
    def note_interaction(self, pid, now, effort=0.002, intensity=1.0):
        self.advance(now)
        c, r = self.core, self.rel(pid)
        # Normal frictionless chatting gradually builds both familiarity and affinity
        # Small per-turn affinity bump ensures regular chat warms relationships even without big positive events
        r.familiarity = clamp(r.familiarity + 0.005 * (1 - r.familiarity), 0, 1)
        if r.tension_now(now) < 0.2:
            r.affinity = clamp(r.affinity + 0.003 * (1 - r.affinity))
        r.interaction_count += 1
        r.last_interaction_at, r.unanswered = now, 0
        # Strangers cost slightly more effort; message length and tension are supplied as intensity by the caller
        # Chatting with close peers takes less effort
        social = ((0.004 + 0.003 * (1 - r.closeness) ** 2) * (1 - 0.5 * r.closeness)
                  * clamp(intensity, 0.5, 1.5))
        self._interaction_costs = [x for x in self._interaction_costs if now - x[0] < INTERACTION_WINDOW]
        social = min(social, max(0.0, SOCIAL_COST_CAP - sum(x[1] for x in self._interaction_costs)))
        energy = min(max(0.0, effort), max(0.0, ENERGY_COST_CAP - sum(x[2] for x in self._interaction_costs)))
        if social > 0.0 or energy > 0.0:
            self._interaction_costs.append((now, social, energy))
        c.social_need = clamp(c.social_need - social)
        c.energy = clamp(c.energy - energy, 0, 1)
        if self.sleep_time(now):                 # If woken during sleep time, go back to sleep after 5 minutes of quiet
            c.awake_until = max(c.awake_until, now + 5 * 60)
        self._update_mode(now)

    # ---------- 2.5 State -> Behavior ----------
    def decide(self, m: Msg, now, session=None, fresh_event=False) -> Decision:
        """fresh_event: True when this message just triggered an emotion event.
        Skips within-session smoothing so genuine reactions (like being criticized)
        aren't damped back toward the previous turn's tier."""
        self.advance(now)
        c, r, P = self.core, self.rel(m.person_id), PERSONALITY
        fp, fa, fd = self.felt(now)
        tension = r.tension_now(now)
        parts = {
            # Normal polite chat doesn't require closeness; don't stack extra closeness bonus for familiar peers
            "basic courtesy": 0.14 * (1 - r.closeness) * (1 - tension) if m.directed else 0.0,
            "you are close": 0.30 * r.closeness,
            "the topic interests you": 0.25 * m.interest * (0.5 + 0.5 * P["curiosity"]),
            "they need you": 0.20 * m.need,
            "mood": 0.15 * fp,
            "social battery": 0.10 * c.social_need,
            "energy": 0.15 * (c.energy - 0.5),
            "still a bit sore about something": -0.35 * tension,
            "said directly to you": 0.10 if m.directed else 0.0,
            # Unmentioned in group chat: may still chime in when in a good state
            "feel like joining in": 0.0 if m.directed else 0.10 * P["curiosity"],
            "want some time alone": -0.10 if c.mode == "solitude" else 0.0,
            "absorbed in something else": -0.15 * c.momentum * (1 - m.interest),   # Less relevant messages are more unwelcome interruptions
        }
        score = sum(parts.values())
        if session:                                # Smooth scores within a session to prevent turn-by-turn tier jitter
            prev = self._session_score.get(session)
            if prev and now - prev[0] < 600 and not fresh_event:
                score = 0.6 * score + 0.4 * prev[1]
            self._session_score[session] = (now, score)
        tier = next((t for th, t in TIERS if score >= th), 0)

        # -- Floor guarantees: mood may shorten replies, but never ignore key people or emergencies --
        if m.directed:
            tier = max(tier, 1)                    # Always respond at least briefly when addressed directly
        if m.need >= 0.8 and r.familiarity >= 0.3:
            tier = max(tier, 3 if r.closeness >= 0.5 else 2)   # Urgent matters from familiar peers override mood
        if not m.directed and tier <= 1:
            tier = 0                               # Unmentioned in group chat with no interest: do not interject
        # In solitude mode, defer non-urgent messages from strangers instead of forcing a brushed-off reply
        defer = (tier == 1 and c.mode == "solitude" and r.closeness < 0.5 and m.need < 0.6)

        neg = min(parts, key=parts.get)
        pos = max(parts, key=parts.get)
        if tier >= 3:
            reason = pos
        elif parts[neg] < -0.02:
            reason = neg
        else:
            reason = "you do not know them well" if r.closeness < 0.35 else "the topic is so-so"


        # -- Emotional expression: shown only when intensity * familiarity * expressiveness is high enough --
        inten, ep = self.dominant(now)
        d = inten * (0.3 + 0.7 * r.familiarity) * (0.5 + P["expressiveness"])
        if m.asks_mood:
            d += 0.20
        disclosure = 2 if d >= 0.45 else (1 if d >= 0.20 else 0)

        stance = []
        # Require inten >= 0.15 (matching the mood summary display threshold)
        # so expression cues disappear once an emotion fades out of the summary
        # Use general wording for positive emotions since apologies and thanks hit this path too, not only praise
        if (ep and inten >= 0.15 and ep.source == m.person_id
                and P["tsundere"] >= 0.3 and r.closeness >= 0.5):
            stance.append("will not admit to caring" if EMOTIONS[ep.label][0] < 0 else "happy inside, acting cool about it")
        if ep and ep.label == "pride" and inten >= 0.3 and P["tsundere"] >= 0.3 and r.closeness >= 0.35:
            stance.append("would love to show off but acts as if it were nothing")
        if fa > 0.45 and fp > 0.2:
            stance.append("talks more and faster")
        if c.energy < 0.3:
            stance.append("sleepy, slow to react")
        if c.mode == "solitude":
            stance.append("rarely keeps a topic going; does not keep announcing being tired or wanting to be alone, and stays friendly")
        elif tension < 0.2 and fp > -0.12:
            # Add mild warmth in normal states and extra closeness with close peers to offset a cool baseline
            if r.closeness >= 0.6:
                stance.append("warmer and a bit clingy with people close to you, happy to add a line or two and to check on them now and then, but not sappy")
            elif tier >= 3:
                stance.append("friendly, with some warmth, not dismissive")
        return Decision(round(score, 3), tier, reason, disclosure, stance, parts, defer)

    def reach_score(self, pid, now, share_urge=0.0):
        """Urge score to proactively contact someone; triggers only above REACH_THRESHOLD and past cooldown."""
        self.advance(now)
        c, r, P = self.core, self.rel(pid), PERSONALITY
        hours = (now - r.last_interaction_at) / HOUR
        # Weight closeness higher and factor in missing someone (grows with time since last chat)
        # Recent-chat suppression lasts 3h; urge for close peers builds after ~4h of silence
        s = (0.30 * max(c.social_need, 0.0) + 0.45 * share_urge + 0.35 * r.closeness
             + 0.10 * self.felt(now)[0]
             + 0.10 * min(1.0, hours / 4) * r.closeness             # Missing someone
             - 0.25 * (1 - P["sociability"]) * (1 - r.closeness)   # Social anxiety: reluctant to initiate with unfamiliar people
             - 0.15 * r.unanswered                                  # Avoid double-texting after an unanswered outreach
             - 0.30 * max(0.0, 1 - hours / 3)                       # Skip if chatted recently
             - 0.20 * r.tension_now(now))
        ok = (s >= REACH_THRESHOLD and now - r.last_proactive_at >= REACH_COOLDOWN
              and c.mode == "normal" and not self.sleep_time(now))
        return round(s, 3), ok

    def share_urge(self, now):
        """Return whether there is something exciting to share (recent strong discovery or accomplishment)."""
        return max([e.intensity(now) for e in self.episodes
                    if e.label in ("interest", "pride", "joy")] or [0.0])

    # ---------- 2.6 State summary for the model ----------
    def summary(self, m: Msg, dec: Decision, now) -> str:
        """Translate numeric state into brief prose; hiding raw numbers saves tokens and prevents over-interpreting decimals."""
        c, r = self.core, self.rel(m.person_id)
        fp, fa, _ = self.felt(now)
        mood = ("awful" if fp < -0.45 else "a bit low" if fp < -0.12 else
                "calm" if fp < 0.30 else "good" if fp < 0.60 else "great")
        bits = [f"mood is {mood}"]
        inten, ep = self.dominant(now)
        if ep and inten >= 0.15:
            bits.append(f"{EMOTION_WORDS[ep.label]} ({ep.cause})" if ep.cause else EMOTION_WORDS[ep.label])
        if c.energy < 0.25:
            bits.append("very tired")
        elif c.energy < 0.45:
            bits.append("a bit tired")
        if c.sleep_debt > 0.2:
            bits.append("short on sleep")
        if c.social_need < -0.6:
            bits.append("a bit worn out by people, not because of them")
        elif c.social_need > 0.45:
            bits.append("would like some company")
        who = ("you know each other very well and are close" if r.closeness >= 0.6 else "you know each other fairly well" if r.closeness >= 0.35 else
               "you have met but are not close" if r.familiarity >= 0.15 else "a stranger (just met; not being close does not mean disliking them)")
        if r.tension_now(now) >= 0.2:
            who += ", but something from earlier still feels a bit sore"
        show = ["Do not show the feeling", "Let the feeling show only in your tone, do not name it", "Say how you feel if asked or if it fits"][dec.disclosure]
        lines = [f"[How $ME feels] {'; '.join(bits)}.",
                 f"[The other person] {r.name or m.person_id}: {who}.",
                 # Deferral is handled by the outer queue; the model replies naturally later instead of sending a refusal now
                 f"[How to reply this time] {TIER_GUIDE[dec.tier]} (mainly because: {dec.reason})."
                 + (f" {show}." if inten >= 0.15 else "")]
        if dec.stance:
            lines.append(f"[How it shows] {'; '.join(dec.stance)}.")
        return "\n".join(lines)

    # ---------- 2.7 Persistence ----------
    def _log_event(self, ev, now, applied):
        a = ev.ap
        cur = self.db.execute(
            "INSERT INTO events(ts,type,actor_id,summary,desirability,importance,agency,"
            "unexpected,coping,boundary,topics,judged_by,confidence,applied) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now, ev.type, ev.actor, ev.summary, a.desirability, a.importance, a.agency,
             a.unexpected, a.coping, int(a.boundary), json.dumps(list(a.topics), ensure_ascii=False),
             ev.judged_by, ev.confidence, int(applied)))
        return cur.lastrowid

    def _snapshot(self, now, event_id=None):
        c, f = self.core, self.felt(now)
        self.db.execute(
            "INSERT INTO state_history(ts,mood_p,mood_a,mood_d,felt_p,felt_a,felt_d,energy,"
            "social_need,sleep_debt,mode,cause_event_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (now, *c.mood, *f, c.energy, c.social_need, c.sleep_debt, c.mode, event_id))

    def save(self):
        c = self.core
        self.db.execute(
            "INSERT OR REPLACE INTO core_state(id,mood_p,mood_a,mood_d,off_p,off_a,off_d,energy,"
            "social_need,sleep_debt,momentum,activity,awake_until,mode,mode_since,updated_at) "
            "VALUES(1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (*c.mood, *c.offset, c.energy, c.social_need, c.sleep_debt, c.momentum, c.activity,
             c.awake_until, c.mode, c.mode_since, c.updated_at))
        self.db.execute("DELETE FROM emotion_episodes")
        for e in self.episodes:
            self.db.execute(
                "INSERT INTO emotion_episodes(label,intensity0,created_at,half_life,source_person_id,cause)"
                " VALUES(?,?,?,?,?,?)", (e.label, e.intensity0, e.created_at, e.half_life, e.source, e.cause))
        for r in self.rels.values():
            self.db.execute(
                "INSERT OR REPLACE INTO relationships VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (r.person_id, r.name, r.role, r.familiarity, r.affinity, r.trust, r.tension, r.tension_at,
                 r.interaction_count, r.last_interaction_at, r.last_proactive_at, r.unanswered))
        for tp, w in self.interests.items():
            self.db.execute("INSERT OR REPLACE INTO interests(topic,weight) VALUES(?,?)", (tp, w))
        self.db.execute("INSERT OR REPLACE INTO interaction_budget(id,recent) VALUES(1,?)",
                        (json.dumps(self._interaction_costs),))
        self.db.execute("INSERT OR REPLACE INTO sleep_plan(id,plans) VALUES(1,?)",
                        (json.dumps(self.sleep_plans),))
        self.db.commit()

    def _load(self):
        row = self.db.execute("SELECT * FROM core_state WHERE id=1").fetchone()
        if row:
            self.core = Core([row["mood_p"], row["mood_a"], row["mood_d"]],
                             [row["off_p"], row["off_a"], row["off_d"]], row["energy"],
                             row["social_need"], row["sleep_debt"], row["momentum"], row["activity"],
                             row["awake_until"], row["mode"], row["mode_since"], row["updated_at"])
        for x in self.db.execute("SELECT * FROM emotion_episodes"):
            self.episodes.append(Episode(x["label"], x["intensity0"], x["created_at"], x["half_life"],
                                         x["source_person_id"], x["cause"] or "", x["id"]))
        for x in self.db.execute("SELECT * FROM relationships"):
            self.rels[x["person_id"]] = Relationship(*tuple(x))
        for x in self.db.execute("SELECT topic, weight FROM interests"):
            self.interests[x["topic"]] = x["weight"]
        budget = self.db.execute("SELECT recent FROM interaction_budget WHERE id=1").fetchone()
        if budget:
            self._interaction_costs = json.loads(budget[0])
        plans = self.db.execute("SELECT plans FROM sleep_plan WHERE id=1").fetchone()
        if plans:
            self.sleep_plans = json.loads(plans[0])


# ================================================================
# 3. Schema
# ================================================================

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS core_state(
  id INTEGER PRIMARY KEY CHECK(id=1),
  mood_p REAL, mood_a REAL, mood_d REAL,
  off_p REAL, off_a REAL, off_d REAL,
  energy REAL, social_need REAL, sleep_debt REAL, momentum REAL,
  activity TEXT, awake_until REAL, mode TEXT, mode_since REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS emotion_episodes(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  label TEXT NOT NULL, intensity0 REAL NOT NULL, created_at REAL NOT NULL,
  half_life REAL NOT NULL, source_person_id TEXT, cause TEXT);
CREATE TABLE IF NOT EXISTS relationships(
  person_id TEXT PRIMARY KEY, name TEXT, role TEXT,
  familiarity REAL, affinity REAL, trust REAL, tension REAL, tension_at REAL,
  interaction_count INTEGER, last_interaction_at REAL, last_proactive_at REAL, unanswered INTEGER);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL, type TEXT NOT NULL, actor_id TEXT, summary TEXT,
  desirability REAL, importance REAL, agency TEXT, unexpected REAL, coping REAL,
  boundary INTEGER, topics TEXT, judged_by TEXT, confidence REAL,
  applied INTEGER DEFAULT 1, significant INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_lookup ON events(type, actor_id, ts);
CREATE TABLE IF NOT EXISTS state_history(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
  mood_p REAL, mood_a REAL, mood_d REAL, felt_p REAL, felt_a REAL, felt_d REAL,
  energy REAL, social_need REAL, sleep_debt REAL, mode TEXT, cause_event_id INTEGER);
CREATE INDEX IF NOT EXISTS idx_hist_ts ON state_history(ts);
CREATE TABLE IF NOT EXISTS interests(
  topic TEXT PRIMARY KEY, weight REAL NOT NULL, keywords TEXT, updated_at REAL);
CREATE TABLE IF NOT EXISTS interaction_budget(
  id INTEGER PRIMARY KEY CHECK(id=1), recent TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sleep_plan(
  id INTEGER PRIMARY KEY CHECK(id=1), plans TEXT NOT NULL);
"""


if __name__ == "__main__":
    t0 = 1_800_000_000.0
    eng = Engine(now=t0)
    eng.rels["owner"] = Relationship("owner", "the owner", "owner", 0.85, 0.70, 0.80)
    print(eng.summary(Msg("owner"), eng.decide(Msg("owner"), t0), t0))
