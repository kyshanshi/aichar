"""Long-term memory service: consolidation (write) and recall (retrieval)."""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from aichar.core.clock import Clock
from aichar.core.config import MemoryConfig
from aichar.core.events import ChatRef, InboundMessage
from aichar.core.terms import mentions
from aichar.llm_router import AllModelsFailed, ChatMessage, LLMRouter
from aichar.storage.repos import MemoryItem, MemoryRepo, MessageRepo, StateRepo, StoredMessage

from . import care
from .embed import cosine
from .text import grams, relevance, similarity

log = logging.getLogger(__name__)

TASK_CONSOLIDATE = "memory_consolidate"
SAME_MEMORY = 0.6  # Treat two memories as duplicates above this similarity threshold
KNOWN_SEM = 0.60  # During consolidation: pass an old memory to the model for merge check if similarity to a chat line reaches this
SAME_SEM = 0.90  # Consolidation fallback: auto-merge a new memory with the same person's old memory above this similarity
_PROPER = re.compile(r"\b(?:[A-Z][\w-]*|\w*\d\w*)")  # names, model numbers, dates
# Only keep character self-statements containing these keywords (promises, plans); ignore offhand remarks so they do not harden into facts
_COMMITMENT = re.compile(r"(?i)\b(?:promis\w+|agreed|arranged|guarantee[sd]?|made plans|(?:going to|plans to|will|wants to) (?:go|meet|watch|play|eat|visit|come|hang out)\b[^.;]{0,40}\bwith\b|(?:going to|will) (?:help|join|accompany|keep))\b")
_CLAIM_WORDS = re.compile(r"(?i)\b(?:claim(?:s|ed|ing)?|pretend(?:s|ed|ing)?|impersonat\w+|pos(?:es|ed|ing) as)\b")
# Self-statements about remembering/forgetting or past events may be mistaken recollections and must not be stored as facts
_RECOLLECTION = re.compile(r"(?i)\b(?:(?:doesn'?t|does not|didn'?t|did not|can'?t|cannot|couldn'?t) (?:remember|recall|get|receive)|remember(?:s|ed)?|forg[eo]t\w*|nobody|no one|no messages?|the other day|a few days ago|last night|yesterday|just now|last time|that day)\b")
# Summary fallback only matches denial/forgetting markers ("didn't happen", "can't remember"); normal mentions like "yesterday" are kept
# Owner server details from the owner's direct chat must not be recalled in other chats
_OWNER_ONLY = re.compile(r"(?i)\b(?:servers?|vps|ports?|bandwidth|cpu|disk(?: space)?|downtime|uptime|ips?|ip address(?:es)?)\b"
                         r"|\b(?:is|was|are|were|who) connected\b|\bconnections?\b"
                         r"|(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")
_TODO_WORDS = re.compile(r"(?i)\b(?:wants? to|plans? to|planning to|going to|needs? to|has to|about to|hasn'?t|has not|not yet|will|tomorrow|today|tonight|next week|this (?:afternoon|evening|week))\b")  # Events that look like plans or to-dos
_SUMMARY_SLIP = re.compile(r"(?i)\b(?:(?:doesn'?t|does not|didn'?t|did not|can'?t|cannot|couldn'?t) (?:remember|recall|get|receive)|forgot|forgotten|mixed up|misremember\w*|nobody|no one|no messages?|the other day|a few days ago|for days)\b")
DAY = 86400.0
UNSURE_MARK = " (may be a joke)"  # Tag applied during consolidation when a claim's truth is uncertain
ORIGINAL_ITEMS = 2  # Max number of memories to include original quotes for during recall
# Markers of progress or outcome (used to find updates on older summaries)
_PROGRESS = re.compile(r"(?i)\b(?:finish(?:ed|es)|done|complete[sd]?|handed (?:it )?in|submitted|sorted|is over|not going|did(?:n'?t| not) go|cancel\w*|never mind|no longer needed|changed (?:it )?to|switched to|already|passed|got (?:it|the)|settled|decided|ready|fixed|wrapped up)\b")
_SENTENCE = re.compile(r"(?<=[.;!?])\s+|\n")
# Exclude the character's nagging, reminders, and persuasion from summaries and threads
# (Exclude neutral info alerts like "pointed out it's mobile data" and phrases like "took advice")
_NAG = re.compile(r"(?i)\b(?:urg(?:ed|es)|nagg(?:ed|ing)|nags|remind(?:ed|s)|push(?:ed|es)|press(?:ed|es)|advis(?:ed|es)|(?:told|tells) [^.,;]{1,30} (?:to (?:hurry|rest|sleep|eat|drink|go to bed|take (?:a break|care|it easy))|not to (?:stay up|put|skip|forget)))\b")
_NAG_START = re.compile(r"(?i)^(?:(?:and|but|also|then|again|still)\s+)*(?:urged|nagged|reminded|pushed|pressed|advised|told)\b")


_TIME_GRAMS = grams("today tomorrow yesterday tonight morning noon afternoon evening night now later recently soon earlier week day time")


# Do not record dirty jokes or sexual banter from group chats as facts about anyone
_LEWD = re.compile(r"(?i)\b(?:porn\w*|nsfw|horny|sex(?:ual|ting|y)?|naked|nudes?|blow ?job|dick|cock|pussy|cum(?:ming)?|masturbat\w*|bdsm|fetish\w*|orgasm\w*|bondage|dominatrix|sex slave|erotic\w*)\b")
# Do not store transient states or short-term plans as long-term self-facts
_TRANSIENT_SELF = re.compile(r"(?i)^\S+ (?:(?:has |had )?just|is (?:currently|about to|going to|now|still|in the middle of|planning to)|is (?!living|working|studying|learning|going out|seeing|allergic)\w+ing|plans to|will soon)\b")
# Claims by others about the character's origin, creator, or code (matched after normalizing references)
_ABOUT_ME_META = re.compile(r"(?i)\bHIM'?s (?:(?:own|real|older|younger|little|big) )?(?:brother|sister|mom|mother|dad|father|parents?|son|daughter|kid|child|owner|author|creator|maker|developers?|system|program|code|memory|settings|persona|model)\b"
                            r"|\b(?:created|built|made|programmed|coded|designed|trained) HIM\b")
# Core personal profile (location, school/job, schedule, family, pets): always included when chatting with them
_PROFILE = re.compile(r"(?i)\b(?:lives?|living in|dorm|apartment|school|college|university|student|freshman|sophomore|junior|senior|grad(?:uate)?|majors?|majoring|class(?:es)?|schedule|roommates?|works?|job|intern\w*|"
                      r"hometown|family|birthday|years old|stays up|gets up|wakes up|skips breakfast|has a (?:cat|dog|pet|\w+ cat|\w+ dog)|pets?|partner|boyfriend|girlfriend|wife|husband|married|dating)\b")
BASICS_MAX = 5


# Promises to draw/make things belong in work_tasks only, not long-term memory (otherwise abandoned tasks
# snowball as repeated self-reinforcing memories). Completed work and social plans (hanging out, dinner) are still kept
_GOODS = r"(?:drawings?|sketch(?:es)?|paintings?|pictures?|avatars?|wallpapers?|posters?|illustrations?|photos?|slides?|slide deck|presentations?|powerpoint|documents?|docs?|reports?|essays?|drafts?|speech|spreadsheets?|resume)"
_DRAW_OWED = re.compile(r"(?i)\b(?:promis(?:ed|es)|agreed|offered|said (?:he|she|it|they) (?:will|would)|still (?:has|needs|have|need) to|will|is going to|owes?)\b[^,.;]{0,60}\b(?:draw|sketch|paint)\b"
                        rf"|\b(?:promis(?:ed|es)|agreed|offered|still (?:has|needs) to|will|is going to)\b[^,.;]{{0,30}}\b(?:make|write|design|edit|finish|take|do|put together|prepare|send)\b[^,.;]{{0,40}}\b{_GOODS}\b"
                        r"|\b(?:will|is going to|promised to) send\b[^,.;]{0,30}\b(?:when|once|after|later)\b"
                        rf"|\b{_GOODS}\b[^,.;]{{0,30}}\b(?:not (?:done|finished|ready|sent)|unfinished|still in progress|is owed)\b|\b(?:has not|hasn'?t|did not|didn'?t|have not|haven'?t) (?:finish(?:ed)?|sen[dt]|start(?:ed)?|g[eo]t(?:ten)? (?:around )?to)\b[^,.;]{{0,30}}\b{_GOODS}\b"
                        rf"|\bowes\b[^,.;]{{0,30}}\b{_GOODS}\b|\bwaiting for\b[^,.;]{{0,24}}\b{_GOODS}\b")


_CLAUSE = re.compile(r"(?<=[,.;])(?=\s)")


def _lead(clause: str) -> str:
    """A clause without the connecting words in front ("and later Cap said" -> "Cap said")."""
    return re.sub(r"(?i)^(?:(?:and|but|then|so|also|later|again|still|after that|afterwards|finally)\b[\s,]*)+", "", clause.strip())


def drop_draw_owed(text: str, me: str = "$ME", others: set[str] | frozenset[str] = frozenset()) -> str:
    """Drop the clauses saying that the character promised to draw or make something and still owes it; keep the rest.
    Other people's unfinished drawings and promises stay."""
    parts = _CLAUSE.split(text)
    kept, who = [], me
    for p in parts:
        body = _lead(p)
        who = me if body.startswith(me) else next((n for n in others if n and n != me and body.startswith(n)), who if kept or p else me)
        owed = bool(_DRAW_OWED.search(p)) and not (who != me and me not in p)
        if not owed:
            kept.append(p)
    if len(kept) == len(parts):
        return text
    out = "".join(kept).strip(" ,;")
    return out if not out or out.endswith(".") else out + "."


def _owes(text: str, me: str) -> bool:
    """Whether this memory is an unfulfilled promise by the character to draw or make something."""
    return (text.startswith(me) or re.search(rf"\b{re.escape(me)}\b[^,.;]{{0,20}}\b(?:promis|agreed|offered|owes)", text) is not None) and bool(
        _DRAW_OWED.search(text))


def _with_before(text: str, old: str) -> str:
    """Append the prior claim after a corrected one so follow-ups like "didn't you say..." still make sense."""
    old = re.sub(r" ?\(previously: .*?\)", "", old or "").strip()
    if not old or "(previously: " in text:
        return text
    return f"{text} (previously: {old[:90]})"


def _drop_lewd(text: str) -> str:
    """Drop whole sentences with explicit wording (dropping only the clause would leave odd fragments)."""
    parts = re.split(r"(?<=[.;!?])\s+", text or "")
    out = " ".join(p for p in parts if p and not _LEWD.search(p)).strip(",; ")
    if out and out[-1] not in ".!?":
        out += "."
    return out if len(out) > 1 else ""


def _topic_of(text: str) -> str:
    """Extract the topic name from a "topic: state" thread memory."""
    return text.split(": ", 1)[0].strip() if ": " in text else ""


def _parse_threads(raw: str, limit: int = 4) -> list[dict]:
    """Parse threads from consolidation output: [{topic, state, same, keywords}]. Drops malformed entries; returns [] if unparseable."""
    text = (raw or "").strip()
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return []
    out = []
    for t in (data.get("threads") or []) if isinstance(data, dict) else []:
        if not isinstance(t, dict):
            continue
        topic = re.sub(r"[:\s]+", " ", str(t.get("topic") or "")).strip()[:40]
        state = str(t.get("state") or "").strip()[:400]
        if not topic or not state:
            continue
        try:
            same = int(t.get("same") or 0)
        except (TypeError, ValueError):
            same = 0
        kws = t.get("keywords") or []
        kws = " ".join(str(k).strip() for k in kws if str(k).strip())[:300] if isinstance(kws, list) else ""
        out.append({"topic": topic, "state": state, "same": same, "keywords": kws})
    return out[:limit]
SELF_SCOPE = "self"  # Virtual chat ID storing facts the character said about itself
IMPRESSION_DUE = "memory.impression_due:"  # State key prefix marking a direct chat as consolidated and due for an impression update
IMPRESSION_EVERY_H = 20  # Minimum interval between impression updates for the same person (at most one model call per person per day)
DAY_STARTS_AT = 5  # Matches life/day.py: before 5:00 AM counts as the previous day
NAMES_TTL_S = 600
OWN_EARLIER_HOURS = 8  # Include the character's recent statements from other chats within this window to spot contradictions
OWN_EARLIER_MAX = 20
LULL_GAP_S = 1800  # Gap threshold indicating a lull in chat (good time to casually ask verification questions)
VERIFY_COOLDOWN_S = 3 * 3600  # Cooldown before prompting the same verification item again unless directly relevant
_CLOSING = re.compile(r"(?i)(?:ok(?:ay)?|k+|kk|yes|yeah|yep|yup|right|sure|cool|nice|great|good|fine|alright|all right|got it|i see|makes sense|no worries|np|lol|(?:ha)+h?|he(?:he)+|hm+|mm+|oh|ah|thanks|thank you|thx|ty)")
ELSEWHERE_REL = 0.6  # Cross-chat facts or threads require at least two matching keywords (or mentioning that person) to be recalled
FOLLOW_DAYS = 2  # Window (on the due date and 2 days after) to casually follow up on scheduled events
FOLLOW_MAX_SHOWN = 4  # Stop nudging after this many reminders if the character never asks
VAGUE_BELOW = 0.3  # Below this recall strength, mark the memory as only vaguely remembered
ELSEWHERE_HOURS = 3  # Include original excerpts if the person chatted with the character in another chat within this window
# Finding by meaning: cosine similarity is mapped to a relevance of 0..1. At SEM_FLOOR or below two texts count as unrelated,
# SEM_SPAN above it as fully related. These are starting values for bge-small-en-v1.5, not measured on real chats: if
# unrelated memories come up, raise SEM_FLOOR; if related ones are missed, lower it.
# Only the current message is used as the query. Adding earlier lines brings in noise that crowds out the relevant memories.
SEM_FLOOR = 0.60
SEM_SPAN = 0.12
WEEKDAY = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_WD_ORDER = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_WD = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_MONTH_ORDER = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")

IMPRESSION_PROMPT = """Below is what {me} remembers about {name}, and summaries of their last few chats.
Write {me}'s overall impression of {name} in at most 60 words: what kind of person {name} is, what they usually talk about, how they get along, and what to keep in mind when talking to {name}.
Requirements:
- Write the lasting impression, not momentary plans or states (what happens today or tomorrow, being tired these days).
- Only about {name}. Do not attribute {me}'s own situation, or things {me} got wrong, to {name}.
- {trusted}
- Use only the material below and invent nothing; leave out what it does not cover. Output just the text, no heading and no quotation marks.
Earlier impression (may be outdated, newer material wins): {old}
What {me} remembers:
{facts}
Chat summaries:
{episodes}"""

DAY_PROMPT = """Below are {me}'s plan for {date} ({wd}) and the summaries of that day's chats.
Describe the day in at most 90 words, in the third person, starting with "{me}": what {me} did and what mattered in the chats and with whom.
Treat the things in the plan as done as usual; for the chats go by the summaries; invent nothing. Output just the text.
Plan:
{plan}
Chat summaries:
{episodes}
What {me} said about itself:
{self_facts}"""
CLAIM_DAYS = 5  # Days to keep an unverified claim queued to verify with the owner
_CONTACT_QUESTION = re.compile(
    r"(?i)\b(?:anyone|anybody|someone|somebody|who(?:'s| has)?|other people|others|people)\b[^.?!]{0,30}\b(?:contact|messag|text|writ|wrote|talk|chat|reach|dm|look(?:ed|ing)? for)\w*"
    r"|\b(?:contact|messag|text|writ|wrote|talk|chat|dm)\w*(?: to| with)? you\b"
    r"|\b(?:got|get|gotten|receive\w*) (?:any |a |some )?(?:new )?(?:messages?|texts?|dms?)\b"
)

CONSOLIDATE_PROMPT = """Below is a chat log ({place}). "{me}" is the one whose memory you are sorting; the others are the people talking to {me}.
Background: {relation}"@someone this is..." is about the person being mentioned ("@{me} this is my student" says that {me} is their student).
Do three things and output one JSON object: {{"summary": "...", "topics": [...], "items": [...], "threads": [...]}}
1. summary: 1 to 3 sentences (at most 80 words) saying truthfully what the chat was about: who brought up what, what important things were said, what {me} promised or did, and where it ended. Use names, never "he", "she", "they" or "the other person". If it was only greetings without content, write "".
  What {me} claims about the past (what happened, whether anyone wrote, what {me} remembers or does not) must not go into the summary, however sure it sounds: {me} may be wrong. The summary only contains what others said and what the log shows; if {me} guessed or said something wrong and was corrected, write only the corrected result ("$OWNER said that someone claimed to be $ME's brother last night", not "$ME said nobody wrote last night").
  Keep progress and conclusions others report complete instead of blurring them: if someone first said "almost done" and later "gaming now", write "X said there was only one report and it was almost done, later said they were gaming (so it should be finished)", not just "almost done". If something was said to be finished, or clearly is, write that it is finished.
  Leave {me}'s own urging, reminding, advice and caring words (hurry up, don't put it off, go to bed early, eat more) out of summary and threads: they were said in passing, and writing them down would make {me} repeat them again and again. Things {me} clearly promised do go in.
  topics: 2 to 5 topic words for this chat, to find it again later.
2. items: what is worth remembering for a long time, at most {max_items}, [] if there is nothing. Fields of each:
line: the line it is based on (the number after # at the start of the line; for several lines, the most important one)
about: who it is mainly about, using the name in the log; "{me}" if it is about {me}; "" if unclear
kind: "fact" (someone's lasting situation, preference, habit, arrangement) or "event" (something that happened)
text: one sentence, at most 25 words, clear about who and what, with names instead of pronouns
importance: 0 to 1. Birthdays, important arrangements and things said repeatedly are close to 1; ordinary things about 0.4
sure: true or false. true only if the person concerned said it clearly or confirmed it
tone: "serious", "joke" or "unsure". Was it meant seriously, or was it a joke, exaggeration, teasing or anger (look at tone, emoji, context and plausibility: "I'm going to Mars tomorrow" and "I'm going to sell you" are jokes)? If in doubt, "unsure"
claim: true or false. Is it something another person says that {me} cannot verify? What others say about {me}, about where {me} comes from or {me}'s family, about {owner}, about their own relation to {me} or {owner}, and anything passed on about someone who is not there is true; someone describing their own everyday life (where they live, what they like, what keeps them busy) is false; anything {owner} says is always false
keywords: 2 to 5 other words people might use when bringing this up (no need to repeat words in text), for example for "is moving house": ["new apartment", "new place", "relocating"]
due: the day it happens or has to be done (an exam, a trip, an interview, an arrangement, something {me} promised) as "YYYY-MM-DD", worked out from the date of that line ("tomorrow" said on 11-16 is "2026-11-17"); "" if there is no specific day or it is already over
Rules:
- Only record what is certain. Facts about a person must come from that person, or be confirmed by them after someone else said it.
- Do not record {me}'s guesses, assumptions or casual replies. If {me} asks "you can't eat spicy food, right?" and gets no answer, record nothing.
- Do record specific things {me} says about itself that may be asked again later (likes, habits, where {me} lives, how {me} spends the days, what {me} did, where {me} went): about is "{me}", and text only describes {me} without naming others, so that {me} stays consistent. Do not record {me}'s passing states (tired, in a mood, feels like chatting), reactions, jokes or polite phrases. Do record what {me} clearly promised and arranged with others.
- {me}'s recollections are no evidence: what {me} claims to remember or not, whether a message arrived, whether anyone wrote, and past events and times {me} retells ("someone the other day...", "nobody last night...") are not recorded; {me} may be wrong, and only the words of the people concerned count.
- Something is not true just because someone says it. What others say about {me} or {owner}, and the identity or relations they claim, is always written as "X says..." or "X claims to be..." with claim: true, never as a fact. Such statements always get an item of their own (importance at least 0.6), because {me} will have to ask {owner} about them.
- Actions or moods written in brackets ("(pats your head)", "*lies down*") are play, not real events; do not record them.
- Narration in brackets and words spoken for others ("(X comes in and says...)") were typed by that person; nobody else really came. Record them only as "X pretended to be... and said...", claim: true. {me} believing it or playing along does not make it true.
- If {owner} says who uses an IP address or port, record it separately with the full number in text ("$OWNER says port 20443 is used by Robin", "$OWNER says 203.0.113.8 is Robin's phone"); do not shorten the numbers.
- Do not guess, and do not add details that are not in the log.
- Turn relative times such as "tomorrow", "next week" or "next month" into dates using the date of that line ("the 12th of next month" said on 11-16 becomes "December 12").
- When someone mentions their own allergies, things they cannot eat or drink, chronic conditions, injuries, illness or fears (dogs, heights, car sickness), even in passing, it always gets its own fact:
  about is that person, importance 0.9, and text says who and what. If it is over or they can eat it again, record that separately too ("X can eat spicy food again, the stomach is fine now")
  and put the old one into replaces. If it is about a roommate, relative or friend, say whose it is ("Robin's roommate is allergic to seafood"), not as the speaker's own. Do not record jokes like "I'm allergic to work".
- If {me} agreed to draw something, make slides or write a document for someone, leave it out of summary, items and threads (that is tracked elsewhere, and noting it here causes mistakes). Arrangements such as going somewhere or buying someone dinner are recorded as usual.
- Do not record greetings, polite phrases or chatter without content.
- Jokes, heckling, dirty jokes, role-play and teasing in groups are not someone's situation or preference; only record what people say seriously about themselves.
- Do not record {me}'s momentary state or plans ("just...", "is ...ing", "right now", "about to...", "in a bit"), only lasting things that may be asked again.
- The summary only covers what was actually said, without judging or guessing. Write jokes and obvious teasing as "joked that...", and one-sided statements as "X claims...".
3. threads: things from this chat that may come up again, one entry per topic with its **latest state** at the end of the chat, at most 4:
topic: a topic name of 1 to 4 words ("research report", "dinner", "server connection")
state: at most 40 words, how things stand: who said what, how far it is, what the result was (write that it is finished if it is, or that it is off if it is off); names, no pronouns
same: if the earlier topics listed below contain the same matter, its number, and state is the merged latest version (keep earlier key points, newer information wins); otherwise 0
keywords: 1 to 4 other words people might use when bringing it up
Greetings, small talk, jokes and {me}'s own urging or reminding are not topics; {me}'s recollections and unsure statements are not conclusions. [] if there are none.
Output only JSON, no explanation.
---
{transcript}"""


def _pointer_key(chat: ChatRef) -> str:
    return f"memory.upto:{chat.key}"


class MemoryService:
    def __init__(
        self,
        *,
        messages: MessageRepo,
        memories: MemoryRepo,
        state: StateRepo,
        router: LLMRouter,
        clock: Clock,
        config: MemoryConfig,
        persona_name: str,
        owner_ids: dict[str, str],
        owner_title: str,
        timezone: str = "UTC",
        embedder=None,  # memory.embed.Embedder; None uses lexical matching only
        relation: str = "",  # Owner-character relationship (first entry of owner_relation) used as context during consolidation
        quiet_groups: set[str] | frozenset[str] = frozenset(),  # Group chat IDs to observe silently without interjecting
    ) -> None:
        self._quiet_groups = frozenset(quiet_groups)
        self._relation = relation.strip().rstrip(".") + "." if relation.strip() else ""
        self._embedder = embedder
        self._messages = messages
        self._memories = memories
        self._state = state
        self._router = router
        self._clock = clock
        self._cfg = config
        self._me = persona_name
        self._owner_ids = owner_ids
        self._owner_title = owner_title or "the owner"
        # Stopwords excluded from duplicate checks and single-word topic matching (names and common time words appear everywhere)
        self._name_grams = grams(f"{persona_name} {self._owner_title}") | _TIME_GRAMS
        self._tz = ZoneInfo(timezone)
        self._names_cache: tuple[float, dict[str, list[str]]] | None = None  # Known display names per user ID (refreshed every 10 minutes)
        self._verify_shown: dict[int, float] = {}  # Last time each verification item was injected into a prompt (in-memory, reset on restart)
        self._fu_shown: dict[int, int] = {}  # Reminder count per due event (in-memory, reset on restart)
        self._day_tried: dict[str, float] = {}  # Daily summary: last attempted date (retries after 1 hour on failure)

    def _is_owner(self, platform: str, sender_id: str) -> bool:
        return bool(sender_id) and self._owner_ids.get(platform) == sender_id

    def _ago(self, dt: datetime, clock: bool = True) -> str:
        """Format timestamps unambiguously: Today 12:47 (4 min ago), Yesterday 22:53, 2 days ago, (4 days ago).
        Raw dates cause the model to confuse last night with "a couple days ago" or today with last night."""
        now = self._clock.utcnow().astimezone(self._tz)
        t = dt.astimezone(self._tz)
        days = (now.date() - t.date()).days
        hm = f" {t:%H:%M}" if clock else ""
        if days <= 0:
            mins = int((now - t).total_seconds() // 60)
            tail = (" (just now)" if mins < 1 else f" ({mins} min ago)") if clock and mins < 90 else ""
            return f"today{hm}{tail}"
        if days == 1:
            return f"yesterday{hm}"
        if days == 2:
            return f"the day before yesterday{hm}"
        return f"{t:%m-%d}{hm} ({days} days ago)"

    def _span(self, a: datetime, b: datetime) -> str:
        """Format a chat time range: Today 12:40-12:47 (4 min ago); spells out both ends when spanning days."""
        ta, tb = a.astimezone(self._tz), b.astimezone(self._tz)
        if (tb - ta).total_seconds() < 60:
            return self._ago(b)
        if ta.date() == tb.date():
            end = self._ago(b)  # "Today 12:47 (4 min ago)"
            return f"{self._ago(a)} to {end[end.index(f'{tb:%H:%M}'):]}"
        return f"{self._ago(a)} to {self._ago(b)}"

    def _display_name(self, platform: str, m: StoredMessage) -> str:
        if m.role == "assistant":
            return self._me
        if self._is_owner(platform, m.sender_id):
            return self._owner_title
        return m.sender_name or "someone"

    # ------------------------------------------------------------------ Recall
    async def recall(self, msg: InboundMessage, history: list[StoredMessage]) -> str:
        """Select memories useful for this reply and format them for the prompt; returns "" if none apply. No model calls."""
        memories = await self._recall_memories(msg, history)
        memories = "\n".join(x for x in (await self._impression(msg), await self._basics(msg), await self._care(msg, history), memories,
                                         await self._recall_self(msg, history)) if x)
        episodes = await self._recall_episodes(msg, history)
        extra = [await self._days(msg), await self._followups(msg, history) if self._cfg.followups else "",
                 await self._to_verify(msg, history), await self._diary(msg)]
        episodes = "\n".join(x for x in (episodes, *extra) if x)
        if self._cfg.owner_sees_others:
            others = await self._others(msg, history)
        else:
            others = await self._recent_contacts(msg)
        elsewhere = await self._elsewhere(msg)
        body = "\n".join(part for part in (memories, episodes, elsewhere, others) if part)
        same = await self._same_person(msg, history, body)
        return "\n".join(part for part in (body, same) if part)

    async def _diary(self, msg: InboundMessage) -> str:
        """Recent diary entries written by the character when asked about its diary; it decides whether to share them."""
        if not re.search(r"(?i)\b(?:diary|journal)\b", msg.text):
            return ""
        rows = await self._memories.between(("diary",), self._clock.utcnow() - timedelta(days=14),
                                            self._clock.utcnow() + timedelta(minutes=1), limit=40)
        if not rows:
            return "[Your diary] You have not written anything lately."
        lines = [f"- {it.scope.split(':', 1)[-1]}: {it.text[:500]}" for it in rows[-3:]]
        return "[Your diary] (you write it only for yourself; if someone wants to read it, you decide whether and how much to share)\n" + "\n".join(lines)

    async def _same_person(self, msg: InboundMessage, history: list[StoredMessage], body: str) -> str:
        """Aliases used by the same account across chats.
        Only includes people relevant to this turn: the current speaker or anyone named in recalled memories, the current message, or recent turns."""
        now = self._clock.utcnow().timestamp()
        if self._names_cache is None or now - self._names_cache[0] > NAMES_TTL_S:
            try:
                self._names_cache = (now, await self._messages.names_by_sender())
            except Exception:
                log.exception("Failed to load account aliases; omitting for this turn")
                return ""
        names = self._names_cache[1]
        seen_text = " ".join([body, msg.text, msg.sender_name or ""] + [f"{h.sender_name} {h.text}" for h in history[-10:]])
        lines = []
        for sid, alias in names.items():
            alias = [a for a in alias if a and a != self._me]
            if len(alias) < 2:
                continue
            if sid != msg.sender_id and not any(a in seen_text for a in alias):
                continue
            if self._is_owner(msg.chat.platform, sid):
                lines.append(f"- {', '.join(alias)} are all {self._owner_title} (the same account)")
            else:
                lines.append(f"- {', '.join(alias)} are the same person (one account, different names in different places)")
        return ("[Different names for the same person]\n" + "\n".join(lines)) if lines else ""

    async def _elsewhere(self, msg: InboundMessage) -> str:
        """Recent raw transcripts from other chats.
        Without this, group chat messages sent minutes earlier would be invisible in a direct chat
        because group chats wait to accumulate messages or stay idle for 3 hours before consolidation.
        Includes: (1) exchanges with the current speaker in other chats within the last 3 hours;
        (2) recent group chats where the character spoke when the speaker mentions a group in direct chat."""
        if not (self._cfg.share_across_chats or self._is_owner(msg.chat.platform, msg.sender_id)):
            return ""
        now = self._clock.utcnow()
        since = now - timedelta(hours=ELSEWHERE_HOURS)
        p = msg.chat.platform
        chats = [c for c, _ in await self._messages.chats_since(p, since, sender_id=msg.sender_id)
                 if c.key != msg.chat.key]
        if msg.chat.chat_type == "private" and re.search(r"(?i)\bgroup\b", msg.text):
            chats += [c for c, _ in await self._messages.chats_since(p, since, role="assistant", chat_type="group")
                      if c.key != msg.chat.key and c not in chats]
        lines = []
        for chat in chats:
            if len(lines) >= 2:
                break
            talk = [m for m in await self._messages.recent(chat, 12) if m.created_at >= since and m.text.strip()]
            if not talk:
                continue
            if self._own_words_only(chat) and not any(m.role == "assistant" for m in talk):
                continue  # Exclude read-only group stretches where the character did not speak
            where = "in a group" if chat.chat_type == "group" else (
                f"direct chat with {self._owner_title}" if self._is_owner(p, chat.chat_id) else
                f"direct chat with {talk[-1].sender_name or 'someone'}" if talk[-1].role == "user" else "a direct chat")
            said = " ".join(f"{self._display_name(p, m) if m.role == 'user' else 'You'} “{m.text[:240]}”" for m in talk)
            lines.append(f"- {where} ({self._span(talk[0].created_at, talk[-1].created_at)}): {said}")
        if not lines:
            return ""
        return ("[Chats just now, elsewhere] (you were part of these, saw them and remember them; “You” are your own words)\n"
                + "\n".join(lines))

    # ------------------------------------------------------------------ Semantic search
    async def _meaning(self, query: str, items: list[MemoryItem]) -> dict[int, float]:
        """Semantic relevance (0..1, same scale as lexical score) of each memory to the current topic, or empty if no embedding model is configured.
        Vectors are cached in memory_vectors and recomputed when text changes (e.g., rewritten impressions or summaries). Falls back to lexical matching on any error."""
        raw = await self._closeness([query], items)
        return {i: max(0.0, min(1.0, (c - SEM_FLOOR) / SEM_SPAN)) for i, c in raw.items()}

    async def _same_meaning(self, text: str, pool: list[MemoryItem]) -> MemoryItem | None:
        """Fallback deduplication for rephrased memories of the same kind and subject. Events are excluded since similar actions on different days are distinct."""
        if _COMMITMENT.search(text):
            return None  # e.g., "promised Mika..." and "promised NeMo..." score ~0.92 semantically but refer to different people
        close = await self._closeness([text], pool)
        best = max(close.items(), key=lambda kv: kv[1], default=(0, 0.0))
        old = next((e for e in pool if e.id == best[0]), None) if best[1] >= SAME_SEM else None
        if old is not None and set(_PROPER.findall(old.text)) != set(_PROPER.findall(text)):
            return None  # Treat entries mentioning different proper names or model numbers as distinct
        return old

    async def _closeness(self, queries: list[str], items: list[MemoryItem]) -> dict[int, float]:
        """Raw max cosine similarity between each memory and the query texts, or empty if no embedding model is available or on error."""
        queries = [q for q in queries if q.strip()]
        if self._embedder is None or not items or not queries:
            return {}
        try:
            name = self._embedder.name
            texts = {it.id: f"{it.text} {it.keywords}".strip() for it in items}
            hashes = {i: hashlib.sha1(t.encode("utf-8")).hexdigest() for i, t in texts.items()}
            have = await self._memories.vectors(list(texts), name)
            todo = [i for i in texts if i not in have or have[i][0] != hashes[i]]
            vecs = {i: v for i, (h, v) in have.items() if i not in todo}
            out = await asyncio.to_thread(self._embedder.encode, queries + [texts[i] for i in todo])
            qvs, new = out[:len(queries)], dict(zip(todo, out[len(queries):]))
            if new:
                await self._memories.save_vectors({i: (hashes[i], v) for i, v in new.items()}, name)
            vecs.update(new)
            return {i: max(cosine(q, v) for q in qvs) for i, v in vecs.items()}
        except Exception:
            log.exception("Semantic memory lookup failed; falling back to lexical matching")
            return {}

    # ------------------------------------------------------------------ Impressions, daily summaries, and scheduled events
    def _local_day(self, dt: datetime) -> str:
        """Map a timestamp to its logical day (before 05:00 counts as the previous day)."""
        return f"{dt.astimezone(self._tz) - timedelta(hours=DAY_STARTS_AT):%Y-%m-%d}"

    async def _basics(self, msg: InboundMessage) -> str:
        """Always include basic profile facts about the current speaker (housing, school/work, schedule) regardless of topic.
        Otherwise, details like living in a dorm would not be recalled during unrelated conversations such as dinner."""
        if not msg.sender_id:
            return ""
        items = [it for it in await self._memories.about(msg.sender_id, "", limit=60)
                 if it.kind == "fact" and _PROFILE.search(it.text) and not it.text.startswith(self._me)]
        if not items:
            return ""
        items.sort(key=lambda it: (it.importance, it.created_at), reverse=True)
        name = self._owner_title if self._is_owner(msg.chat.platform, msg.sender_id) else (msg.sender_name or "them")
        return f"[The basics you know about {name}]\n" + "\n".join(f"- {it.text}" for it in items[:BASICS_MAX])

    async def _care(self, msg: InboundMessage, history: list[StoredMessage] | tuple = ()) -> str:
        """Health notes and dietary restrictions: always include the current speaker's (topic-independent, no decay) plus anyone named in the message."""
        if not msg.sender_id:
            return ""
        now = self._clock.utcnow()
        owner = self._is_owner(msg.chat.platform, msg.sender_id)
        name = self._owner_title if owner else (msg.sender_name or "them")
        own = lambda it, n: (it.kind in ("fact", "event") and it.subject_name != self._me  # noqa: E731
                             and not it.text.startswith(self._me))
        mine = [it for it in await self._memories.about(msg.sender_id, "", limit=400)
                if it.subject_id == msg.sender_id and own(it, name)]
        out = []
        got = care.pick(mine, name, now)
        if got:
            out.append(f"[Always keep in mind: {name}'s health and food limits] (always think of it when food, drinks, going out, sports, gifts or health come up, and say something if needed; "
                       "otherwise do not mention it, and do not remind them every time)\n" + "\n".join(f"- {it.text}" for it in got))
        # Avoid pretending to know if the speaker mentions an injury that belongs to someone else
        part = care.recovering(msg.text)
        if part and not any(part in x for x in [*(it.text for it in mine), *(h.text for h in history)]):
            out.append(f"[{name} never told you] You have no record of what {name} means by “{part}”, and {name} never mentioned it: do not act as if you knew (“glad it's better”), "
                       f"just ask what happened. Similar things you heard elsewhere belong to other people, not to {name}.")
        known = await self._memories.candidates(msg.chat.key, everywhere=self._cfg.share_across_chats,
                                                all_groups=owner and msg.chat.chat_type == "private")
        others: dict[str, list[MemoryItem]] = {}
        for it in known:
            if it.subject_id and it.subject_id != msg.sender_id and mentions(it.subject_name, msg.text) and own(it, ""):
                others.setdefault(it.subject_name, []).append(it)
        if not owner and mentions(self._owner_title, msg.text):  # Include the owner's dietary notes when someone talks about the owner's food or drinks
            oid = self._owner_ids.get(msg.chat.platform, "")
            others.setdefault(self._owner_title, [it for it in known if it.subject_id == oid and own(it, "") and not self._owner_secret(it.scope, it.text)])
        for n, items in list(others.items())[:2]:
            hit = care.pick(items, n, now, 3)
            if hit:
                out.append(f"[{n}'s health and food limits] (these are {n}'s, not {name}'s; only mention them if asked or if someone wants to get {n} something to eat or drink, do not bring them up)\n"
                           + "\n".join(f"- {it.text}" for it in hit))
        return "\n".join(out)

    async def _impression(self, msg: InboundMessage) -> str:
        """Overall impression of the current speaker (the peer in direct chat or the sender in group chat)."""
        scope = f"impression:{msg.chat.platform}:private:{msg.sender_id}"
        it = await self._memories.single("impression", scope)
        if it is None:
            return ""
        who = self._owner_title if self._is_owner(msg.chat.platform, msg.sender_id) else (it.subject_name or "them")
        return f"[Your impression of {who}] {it.text}"

    def _day_refs(self, text: str) -> list[str]:
        """Which earlier days a message mentions (yesterday, last week, the 12th, Wednesday...), newest first, at most 3."""
        today = datetime.strptime(self._local_day(self._clock.utcnow()), "%Y-%m-%d").date()
        t = text.lower()
        days: list = []

        def take(pattern: str) -> list[re.Match]:
            nonlocal t
            hits = list(re.finditer(pattern, t))
            t = re.sub(pattern, " ", t)
            return hits

        if take(r"\b(?:the )?day before yesterday\b"):
            days.append(today - timedelta(days=2))
        if take(r"\byesterday\b|\blast night\b"):
            days.append(today - timedelta(days=1))
        for m in take(r"\b(\d{1,2}|two|three|four|five|six) days ago\b"):
            n = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}.get(m.group(1)) or int(m.group(1))
            if n:
                days.append(today - timedelta(days=n))
        if take(r"\b(?:the other day|these days|(?:the )?(?:past|last) (?:few|couple of) days|a few days ago)\b"):
            days += [today - timedelta(days=n) for n in (1, 2, 3)]
        for m in take(rf"\b{_WD}s? (?:of )?last week\b|\blast week(?:'s| on)? {_WD}\b"):  # that day in the previous week
            wd = _WD_ORDER.index((m.group(1) or m.group(2))[:3])
            days.append(today - timedelta(days=today.weekday() + 7 - wd))
        if take(r"\blast week\b"):
            days += [today - timedelta(days=n) for n in range(1, 8)]
        found = [(m.group(1), m.group(2)) for m in take(rf"\b{_MONTH}\.? (\d{{1,2}})(?:st|nd|rd|th)?\b")]
        found += [(m.group(2), m.group(1)) for m in take(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_MONTH}\b")]
        found += [("", m.group(1)) for m in take(r"\bthe (\d{1,2})(?:st|nd|rd|th)\b")]
        for month, d in found:
            mo = _MONTH_ORDER.index(month[:3]) + 1 if month else today.month
            try:
                day = today.replace(month=mo, day=int(d))
                if day >= today:  # "the 12th" said on the 10th is last month's, "December 30" said in January last year's
                    day = day.replace(year=day.year - 1) if month else (
                        today.replace(day=1) - timedelta(days=1)).replace(day=int(d))
            except ValueError:
                continue
            days.append(day)
        for m in take(rf"\b(?:last |on )?{_WD}\b"):  # a weekday on its own: the most recent one that is over
            days.append(today - timedelta(days=(today.weekday() - _WD_ORDER.index(m.group(1)[:3])) % 7 or 7))
        return [f"{d:%Y-%m-%d}" for d in sorted(set(days), reverse=True)][:3]

    async def _days(self, msg: InboundMessage) -> str:
        """Daily summary for a referenced past date (one paragraph per day, generated during sweep)."""
        lines = []
        for day in self._day_refs(msg.text):
            it = await self._memories.single("day", f"day:{day}")
            if it is not None:
                d = datetime.strptime(day, "%Y-%m-%d")
                text = it.text if self._is_owner(msg.chat.platform, msg.sender_id) else self._redact(it.text)
                if text:
                    lines.append(f"- {self._ago(it.created_at, clock=False)} ({d:%m-%d}, {WEEKDAY[d.weekday()]}): {text}")
        return ("[Those days]\n" + "\n".join(lines)) if lines else ""

    async def _followups(self, msg: InboundMessage, history: list[StoredMessage]) -> str:
        """Due events (exams, appointments, promises) the character can casually follow up on.
        Stops surfacing once the character mentions it after the due date or after repeated reminders."""
        today = self._local_day(self._clock.utcnow())
        first = f"{datetime.strptime(today, '%Y-%m-%d') - timedelta(days=FOLLOW_DAYS):%Y-%m-%d}"
        items = [it for it in await self._memories.due_between(first, today)
                 if it.scope == msg.chat.key
                 or (msg.chat.chat_type == "private" and it.subject_id and it.subject_id == msg.sender_id)]
        lines = []
        for it in items[:3]:
            g = grams(f"{it.text} {it.keywords}")
            said = [h for h in history if h.role == "assistant" and self._local_day(h.created_at) >= it.due_on]
            if any(relevance(grams(h.text), g) >= 0.33 for h in said):
                await self._memories.mark_followed(it.id)  # Already asked about or discussed
                continue
            self._fu_shown[it.id] = self._fu_shown.get(it.id, 0) + 1
            if self._fu_shown[it.id] > FOLLOW_MAX_SHOWN:
                await self._memories.mark_followed(it.id)  # Reminder limit reached; drop if the character chose not to ask
                continue
            d = datetime.strptime(it.due_on, "%Y-%m-%d")
            when = {0: "today", 1: "yesterday", 2: "the day before yesterday"}.get((datetime.strptime(today, "%Y-%m-%d") - d).days, f"{d:%m-%d}")
            lines.append(f"- {it.text} (the day was {when})")
        if not lines:
            return ""
        return ("[Dates coming up]\n" + "\n".join(lines) + "\nWhen it fits, ask casually how it is going or how it went (on the day itself you can wish them luck). "
                                                 "If they already told you, or it came up earlier, do not ask again; if they are talking about something else, do not force it in.")

    async def _recall_self(self, msg: InboundMessage, history: list[StoredMessage]) -> str:
        """Recall relevant self-facts the character previously stated to keep its story consistent."""
        items = await self._memories.self_facts()
        if not self._is_owner(msg.chat.platform, msg.sender_id):
            # Also filter character self-facts referencing the owner's server or IP logs
            items = [it for it in items if not _OWNER_ONLY.search(it.text)]
        if not items:
            return ""
        topic = msg.text + " " + " ".join(h.text for h in history[-4:])
        q = grams(topic)
        meaning = await self._meaning(msg.text, items)
        scored = sorted(((max(relevance(q, grams(f"{it.text} {it.keywords}")), meaning.get(it.id, 0.0)), it)
                         for it in items), key=lambda x: x[0], reverse=True)
        picked = [it for rel, it in scored[:4] if rel >= 0.2]
        if not picked:
            return ""
        return "[What you have said about yourself (stay consistent)]\n" + "\n".join(f"- {it.text}" for it in picked)

    async def _to_verify(self, msg: InboundMessage, history: list[StoredMessage] | None = None) -> str:
        """Unverified claims from others to verify with the owner in direct chat.

        Only surfaced when: (1) the current message matches at least one keyword of the claim; or
        (2) the conversation has a natural lull (30+ minutes of silence, or a short closing reply like "ok"/"haha"),
        in which case at most one item is included. Each item has a 3-hour cooldown after being surfaced."""
        if msg.chat.chat_type != "private" or not self._is_owner(msg.chat.platform, msg.sender_id):
            return ""
        claims = await self._memories.pending_claims(self._clock.utcnow() - timedelta(days=CLAIM_DAYS))
        if not claims:
            return ""
        history = history or []
        now = self._clock.utcnow()
        topic = msg.text + " " + " ".join(h.text for h in history[-3:] if h.role == "user")
        q = grams(topic) - self._name_grams
        fresh = [c for c in claims if now.timestamp() - self._verify_shown.get(c.id, 0.0) >= VERIFY_COOLDOWN_S]
        related = [c for c in claims if q and relevance(q, grams(f"{c.text} {c.keywords}") - self._name_grams) >= 0.33]
        last = history[-1].created_at if history else None
        lull = (last is None or (now - last).total_seconds() >= LULL_GAP_S
                or bool(_CLOSING.fullmatch(msg.text.strip(" .!~?\n"))))
        if related:
            picked, how = related[:2], f"The chat is on a related topic, so you can casually ask {self._owner_title} whether it is true"
        elif lull and fresh:
            picked, how = fresh[:1], (f"The chat has come to a pause, so you can casually ask whether this is true if you feel like it; "
                                      f"if {self._owner_title} is busy or it does not feel right, do not ask")
        else:
            return ""
        for c in picked:
            self._verify_shown[c.id] = now.timestamp()
        lines = [f"[Things you want to check with {self._owner_title}]"]
        lines += [f"- {self._ago(c.created_at)} {c.text}" for c in picked]
        lines.append(
            f"Others told you these things and you cannot verify them, so you have not taken them as true. {how} "
            f"(if you already asked earlier in this chat, do not ask again, and do not cut in while something serious is being discussed). Once {self._owner_title} has answered, that is what counts."
        )
        return "\n".join(lines)

    async def _recall_episodes(self, msg: InboundMessage, history: list[StoredMessage]) -> str:
        """Prior summaries for this chat: always include the most recent ones, plus older ones matching the current topic.
        Skips summaries whose messages are still inside the active context window."""
        items = await self._memories.episodes([msg.chat.key], limit=60)
        topic = msg.text + " " + " ".join(h.text for h in history if h.role == "user")[-200:]
        q = grams(topic)
        out = []
        if items:
            first_id = min((h.id for h in history if h.id), default=0)
            # Include summaries that have partially scrolled out of the context window
            # Prevents a gap when a summary straddles the window boundary and its older messages drop out
            older = [it for it in items if not first_id or (it.source_from_id or it.source_to_id) < first_id]
            recent = older[: self._cfg.episode_recent]
            rest = older[self._cfg.episode_recent:]
            picked = list(recent)
            if not await self._memories.episodes([msg.chat.key], limit=1, kind="thread"):
                # Fall back to full-session summaries for legacy chats without per-topic entries
                meaning = await self._meaning(msg.text, rest)
                matched = sorted(
                    ((max(relevance(q, grams(f"{it.text} {it.keywords}")), meaning.get(it.id, 0.0)), it)
                     for it in rest), key=lambda x: x[0], reverse=True)
                picked += [it for rel, it in matched[:2] if rel >= 0.34]
            if picked:
                picked.sort(key=lambda it: it.id)
                later = await self._later_news(msg.chat.key, picked)
                title = "[Talked about before with them]" if msg.chat.chat_type == "private" else "[Talked about before in this group]"
                out.append(title + "\n" + "\n".join(f"- {self._ago(it.created_at)} {it.text}{later.get(it.id, '')}"
                                                    for it in picked))
        threads = await self._recall_threads(msg, min((h.id for h in history if h.id), default=0))
        if threads:
            out.append(threads)
        if self._cfg.share_across_chats:  # Topic-matched memories from other chats when cross-chat sharing is enabled
            elsewhere = await self._memories.episodes([msg.chat.key], limit=200, exclude=True, kind="thread")
            if not elsewhere:  # Fall back to full summaries when no per-topic entries exist
                elsewhere = await self._memories.episodes([msg.chat.key], limit=200, exclude=True)
            meaning = await self._meaning(msg.text, elsewhere)
            hits = sorted(((max(relevance(q, grams(f"{it.text} {it.keywords}")), meaning.get(it.id, 0.0)), it)
                           for it in elsewhere), key=lambda x: x[0], reverse=True)
            # Require more than one shared word (e.g., "report" alone is too broad), unless the person's name is mentioned
            recent_text = msg.text + " " + " ".join(h.text for h in history[-6:])
            hits = [it for rel, it in hits[:2]
                    if rel >= ELSEWHERE_REL or mentions(it.subject_name or "", recent_text)]
            if not self._is_owner(msg.chat.platform, msg.sender_id):  # Strip owner server details from non-owner chats
                # Remove entire sentences mentioning servers so no fragments remain
                # Drop whole per-topic entries about servers; for multi-topic summaries, strip only the server sentences
                hits = [it for it in hits if not (it.kind == "thread" and self._owner_secret(it.scope, it.text))]
                hits = [dataclasses.replace(it, text=self._redact(it.text)) if self._owner_scope(it.scope) else it
                        for it in hits]
                hits = [it for it in hits if it.text]
            if hits:
                peer = self._peer_name(msg)
                out.append(f"[From other chats] (these are between you and other people, not {peer}; do not attribute them to {peer})\n" + "\n".join(
                    f"- {self._ago(it.created_at)}, {self._where(it)}: {it.text}" for it in hits))
        return "\n".join(out)

    async def _recall_threads(self, msg: InboundMessage, window_from: int) -> str:
        """Latest state for each topic in this chat matching the current message.
        Avoids pulling whole older summaries that mix multiple topics and carry stale status."""
        items = await self._memories.episodes([msg.chat.key], limit=300, kind="thread")
        # Skip topics whose latest mention is still inside the context window
        items = [it for it in items if not window_from or it.source_to_id < window_from]
        if not items:
            return ""
        meaning = await self._meaning(msg.text, items)
        # Topic notes are terse, so one distinctive keyword match counts, excluding generic terms like the character or owner
        qn = grams(msg.text) - self._name_grams  # Match against the current message only so earlier unrelated turns do not crowd out the real query
        scored = sorted(((max(relevance(qn, grams(f"{it.text} {it.keywords}") - self._name_grams),
                              meaning.get(it.id, 0.0)), it) for it in items), key=lambda x: x[0], reverse=True)
        hits = [it for rel, it in scored[:3] if rel >= 0.33]
        if not hits:
            return ""
        who = "with them" if msg.chat.chat_type == "private" else "in this group"
        return (f"[What you have talked about {who} (the latest state of each matter, go by this)]\n"
                + "\n".join(f"- {it.text} (last came up {self._ago(it.created_at)})" for it in hits))

    async def _later_news(self, scope: str, shown: list[MemoryItem]) -> dict[int, str]:
        """Append later updates for the same matter onto an older summary.

        Prevents acting on stale state (e.g., recalling a reminder to write a report while missing
        a later summary saying the report is finished). Matches on a rare shared keyword in this chat
        plus a completion or status-change cue (e.g., "finished", "done", "canceled"), attaching only the latest one."""
        pool = await self._memories.in_scope(scope, ("episode", "fact", "event"))
        if len(pool) < 2:
            return {}
        df: dict[str, int] = {}
        for it in pool:
            for g in grams(it.text):
                df[g] = df.get(g, 0) + 1
        common = {g for g, n in df.items() if n > max(3, len(pool) * 0.25)}
        shown_ids = {it.id for it in shown}
        out: dict[int, str] = {}
        for old in shown:
            key = grams(old.text) - common - self._name_grams
            if not key:
                continue
            for new in pool:  # Scan newest first so the first match is the latest update
                if new.id in shown_ids or new.created_at <= old.created_at or new.id == old.id:
                    continue
                hit = next((s for s in _SENTENCE.split(new.text)
                            if _PROGRESS.search(s) and grams(s) & key), "")
                if hit:
                    out[old.id] = f" (later, {self._ago(new.created_at)}: {hit.strip()})"
                    break
        return out

    # ------------------------------------------------------------------ Restrict owner server details to owner
    def _owner_scope(self, scope: str) -> bool:
        """Return whether this memory comes from the owner's direct chat (or a daily summary / owner impression that may include it)."""
        platform = scope.split(":", 1)[0]
        owner = self._owner_ids.get(platform, "")
        return bool(owner) and scope.endswith(f"private:{owner}") or scope.startswith("day:")

    def _owner_secret(self, scope: str, text: str) -> bool:
        return self._owner_scope(scope) and bool(_OWNER_ONLY.search(text))

    @staticmethod
    def _redact(text: str) -> str:
        """Remove sentences mentioning servers, ports, or IPs from text shown to non-owners."""
        parts = re.split(r"(?<=[.;!?])\s+", text)
        return " ".join(p for p in parts if p and not _OWNER_ONLY.search(p)).strip()

    def _where(self, it: MemoryItem) -> str:
        """Format where a chat summary took place."""
        if ":group:" in it.scope:
            return "in a group"
        if it.scope.endswith(":" + self._owner_ids.get(it.scope.split(":", 1)[0], "\0")):
            return f"direct chat with {self._owner_title}"
        return f"direct chat with {it.subject_name}" if it.subject_name else "a direct chat"

    async def _others(self, msg: InboundMessage, history: list[StoredMessage] | None = None) -> str:
        """Summarize who recently messaged the character in other direct chats and what was discussed.
        Uses consolidated summaries when available, or recent raw messages otherwise, with no model call.
        With share_across_chats enabled, non-owners can also see this when they ask, while the owner always gets a brief overview."""
        is_owner = self._is_owner(msg.chat.platform, msg.sender_id)
        if msg.chat.chat_type != "private" or not (is_owner or self._cfg.share_across_chats):
            return ""
        asked = bool(_CONTACT_QUESTION.search(msg.text))
        now = self._clock.utcnow()
        hours = self._cfg.others_window_hours * (2 if re.search(r"(?i)\byesterday\b|\blast night\b|\bthe other day\b|\b(?:past|last) (?:few|couple of) days\b|\bthese days\b", msg.text) else 1)
        since = now - timedelta(hours=hours)
        threads = await self._messages.private_threads(msg.chat.platform, msg.sender_id, since, now)
        if not threads:
            if not asked:
                return ""
            return (f"[Has anyone written to you lately] According to the saved log, nobody wrote to you in direct chat in the last {hours:.0f} hours. "
                    "Earlier messages are not covered here, so not finding any does not mean it never happened.")
        scopes = {f"{msg.chat.platform}:private:{t.chat_id}": t for t in threads[:6]}
        digests: dict[str, list[MemoryItem]] = {}
        for ep in await self._memories.episodes(list(scopes), since):
            digests.setdefault(ep.scope, []).append(ep)
        # Include full details only when the owner asks or names someone; otherwise keep a one-line brief to save tokens
        recent_talk = msg.text + " " + " ".join(h.text for h in (history or [])[-4:] if h.role == "user")
        full = bool(_CONTACT_QUESTION.search(recent_talk)) or any(
            mentions(t.name or "", recent_talk) for t in scopes.values())
        claims: dict[str, list[MemoryItem]] = {}
        for c in await self._memories.claims_in(list(scopes)):
            claims.setdefault(c.scope, []).append(c)
        if not full:  # Also expand to full details when the owner's message matches something a contact said
            q = grams(recent_talk)
            all_claims = [c for cs in claims.values() for c in cs]
            meaning = await self._meaning(msg.text, all_claims)
            full = any(max(relevance(q, grams(f"{c.text} {c.keywords}")), meaning.get(c.id, 0.0)) >= 0.33
                       for c in all_claims)
        if not is_owner and not full:
            return ""  # Omit for non-owners unless they specifically ask (only the owner gets the default brief)
        now_local = now.astimezone(self._tz)
        owner_id = self._owner_ids.get(msg.chat.platform, "")
        lines = [f"[Who wrote to you lately] (it is now {now_local:%H:%M} today)"]
        shown = list(scopes.items()) if full else list(scopes.items())[:3]  # Keep the brief version concise by listing only the 3 most recent contacts
        for rank, (scope, t) in enumerate(shown):
            name = self._owner_title if t.chat_id == owner_id else (t.name or "someone")
            sessions = t.sessions or ((t.first_at, t.last_at, t.messages),)
            when = "; ".join(f"{n} message{'' if n == 1 else 's'} {self._span(a, b)}" for a, b, n in sessions[-3:])
            eps = sorted(digests.get(scope, []), key=lambda e: e.id)[-2:]
            covered = max((e.source_to_id for e in eps), default=0)
            parts = []
            said_before = ""
            if claims.get(scope):  # Attach pending or resolved claims from this person so the character connects the claim to the speaker
                said_before = f"What {name} told you: " + "; ".join(
                    f"{self._ago(c.created_at)} {c.text}" + (f" (not yet confirmed with {self._owner_title})" if c.kind == "claim" else "")
                    for c in claims[scope][: 3 if full else 1])
                if full:
                    parts.append(said_before)
                else:  # Include the key line in the brief version so names stay tied to context
                    said_before = said_before[:200] + ("..." if len(said_before) > 200 else "")
            secret = not is_owner and t.chat_id == owner_id  # Strip owner server details when surfacing to non-owners
            if eps:
                texts = [self._redact(e.text) if secret else e.text for e in eps]
                said_eps = " ".join(f"{self._ago(e.created_at)} {x}" for e, x in zip(eps, texts) if x)
                if said_eps:
                    parts.append("You talked about: " + said_eps)
            if covered < t.last_id:  # Show raw messages for recent exchanges not yet consolidated into a summary
                if full and rank < 2:  # Show full two-way transcripts for the two most recent contacts rather than just the last three lines
                    recent = await self._messages.recent(ChatRef(msg.chat.platform, "private", t.chat_id), 16)
                    talk = [m for m in recent if m.id > covered and m.text.strip() and m.created_at >= sessions[-1][0]
                            and not (secret and _OWNER_ONLY.search(m.text))]
                    if talk:
                        said = " ".join(f"{'You' if m.role == 'assistant' else name}: “{m.text[:240]}”" for m in talk)
                        parts.append(f"The words since {self._ago(talk[0].created_at)}: {said}")
                elif t.snippets:
                    snips = [x for x in t.snippets if not (secret and _OWNER_ONLY.search(x))]
                    if snips:
                        parts.append("Lately said: " + "".join(f"“{x[:90]}” " for x in snips))
            detail = " ".join(parts)
            if not full:
                if len(detail) > 45:
                    detail = detail[:150] + "..."
                detail = " ".join(x for x in (said_before, detail) if x)
            lines.append(f"- {name} ({when}{'' if t.replied else ', you have not answered'}) {detail}".rstrip())
        lines.append((
            "You lived through all of this and remember it, names included. Go by the times above: “today” or “a few minutes ago” means it just happened, "
            "not last night. If someone asks who wrote to you or what it was about, give an honest rough answer; if nobody asks, do not report it."
        ))
        return "\n".join(lines)

    async def _recent_contacts(self, msg: InboundMessage) -> str:
        """Anonymous recent contact facts for the owner's direct chat, independent of memory consolidation lag."""
        if msg.chat.chat_type != "private" or not self._is_owner(msg.chat.platform, msg.sender_id):
            return ""
        now = self._clock.utcnow()
        local_now = now.astimezone(self._tz)
        today = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        # Query all of yesterday when explicitly asked; otherwise provide a bounded overview of today and the past 24 hours
        # Label each time window explicitly so the past 24 hours is not mistaken for the character's entire social history
        if re.search(r"(?i)\byesterday\b|\blast night\b", msg.text) and _CONTACT_QUESTION.search(msg.text):
            windows = [("yesterday", today - timedelta(days=1), today - timedelta(microseconds=1))]
        else:
            windows = [("today", today, now), ("the last 24 hours", now - timedelta(days=1), now)]
        results = []
        for label, since, until in windows:
            summary = await self._messages.recent_private_contacts(
                msg.chat.platform, msg.sender_id, since, until,
            )
            results.append((label, since, until, summary))
        if not any(summary.people for _, _, _, summary in results) and not _CONTACT_QUESTION.search(msg.text):
            return ""  # Skip injecting an empty activity block when the topic is unrelated
        lines = ["[Recent contacts]"]
        for label, since, until, summary in results:
            span = f"{since.astimezone(self._tz):%m-%d %H:%M} to {until.astimezone(self._tz):%m-%d %H:%M}"
            if summary.people:
                last = summary.latest_at.astimezone(self._tz)
                detail = f"besides the owner, {summary.people} {'person' if summary.people == 1 else 'people'} sent {summary.messages} direct message{'' if summary.messages == 1 else 's'}, the last one at {last:%m-%d %H:%M}"
            else:
                detail = "no direct messages from anyone else in the saved log"
            lines.append(f"- {label} ({span}): {detail}.")
        lines.append(
            "These are facts from messages received and saved on this platform, not guesses, and they do not say whether you answered. "
            "Use them only when asked about contacts; you may say that someone wrote and when, but do not guess or reveal who it was or what it was about. "
            "Ordinary group chat does not count as someone writing to you; mentions in groups, unsaved messages and other periods are not counted here, "
            "so finding nothing must not be told as nobody ever wrote."
        )
        return "\n".join(lines)

    async def _recall_memories(self, msg: InboundMessage, history: list[StoredMessage]) -> str:
        private = msg.chat.chat_type == "private"
        is_owner = self._is_owner(msg.chat.platform, msg.sender_id)
        items = await self._memories.candidates(
            msg.chat.key,
            group_subject_id=msg.sender_id if private else "",
            all_groups=private and is_owner,  # Allow recalling group chat memories when the owner asks in direct chat
            everywhere=self._cfg.share_across_chats,  # With cross-chat sharing enabled, allow recalling memories from any chat
        )
        if not is_owner:  # Restrict owner server memories to the owner
            items = [it for it in items if not self._owner_secret(it.scope, it.text)]
        if not items:
            return ""
        # Build the topic query from the current message plus the speaker's two preceding messages
        topic = msg.text + " " + " ".join(h.text for h in history if h.role == "user")[-200:]
        q = grams(topic)
        now = self._clock.utcnow()
        meaning = await self._meaning(msg.text, items)  # Run semantic lookup against the current message only

        scored: list[tuple[float, MemoryItem]] = []
        recent_text = msg.text + " " + " ".join(h.text for h in history[-6:])
        for it in items:
            # Take the higher score between lexical (with synonyms) and semantic matching
            rel = max(relevance(q, grams(f"{it.text} {it.keywords}")), meaning.get(it.id, 0.0))
            about_speaker = it.subject_id == msg.sender_id and bool(it.subject_id)
            if self._about_someone_else(it, msg, about_speaker) and rel < ELSEWHERE_REL and not (
                    it.subject_name and it.subject_name in recent_text):
                continue  # Require stronger overlap before pulling in memories about other people from other chats
            if care.kind_of(it.text) in ("lasting", "passing") and it.kind in ("fact", "event") and (
                    it.subject_id and it.subject_name != self._me):
                continue  # Health notes are handled by the health section (expired ones stay out; others' conditions require naming them)
            if about_speaker and it.kind == "fact" and _PROFILE.search(it.text) and not it.text.startswith(self._me):
                continue  # Basic profile facts are already included every turn; skip here to avoid duplication
            # Always recall high-importance unverified claims (and owner verdicts) from this peer in their direct chat
            if private and it.kind.startswith("claim") and it.scope == msg.chat.key:
                about_speaker = True
            if rel < 0.2 and not (about_speaker and it.importance >= 0.6):
                continue  # Skip memories that are neither on-topic nor important facts about the current speaker
            score = (rel + (0.25 if about_speaker else 0.0)) * (0.5 + it.importance) * self._freshness(it, now)
            scored.append((score, it))
        scored.sort(key=lambda x: x[0], reverse=True)

        lines: list[str] = []
        others: list[str] = []  # Place memories about other people from other chats in a separate section to prevent misattribution
        vague: list[str] = []
        used: list[int] = []
        budget = self._cfg.recall_max_chars
        for score, it in scored[: self._cfg.recall_max_items]:
            if score < 0.05:
                break
            if self._freshness(it, now) < VAGUE_BELOW and it.kind in ("fact", "event"):
                # Mark nearly forgotten memories as vague recollections
                if len(vague) < 2:
                    vague.append(f"- {self._ago(it.created_at, clock=False)} {it.text[:45]}...")
                    used.append(it.id)
                continue
            # Include a few relevant items the character read online
            line = f"- {self._ago(it.created_at, clock=it.kind == 'seen')} {it.text}"
            if it.kind == "claim":
                who = "them" if it.scope == msg.chat.key else "someone else"
                line += f" (only their claim: {who} said it and you cannot verify it; do not take it as true unless {self._owner_title} confirms)"
            if len(line) > budget:
                break
            budget -= len(line)
            (others if self._about_someone_else(it, msg, it.subject_id == msg.sender_id and bool(it.subject_id))
             else lines).append(line)
            used.append(it.id)
        if not lines and not vague and not others:
            return ""
        await self._memories.mark_recalled(used)
        out = ["[You remember]\n" + "\n".join(lines)] if lines else []
        words = await self._original_words([it for _, it in scored[:ORIGINAL_ITEMS + 2] if it.id in used])
        if words:
            out.append("[Exact words back then] (how some of the things above were said; read the tone from them: serious or joking)\n" + words)
        if others:
            peer = self._peer_name(msg)
            out.append(f"[What you know about other people from elsewhere] (this is about others, not {peer}; do not attribute it to {peer}. If {peer} mentions something about themselves that only appears here, it is probably a mix-up: do not act as if you had known, just ask. If {peer} asks about themselves and only others' facts are here, say {peer} never told you; do not guess from other people's facts and do not pass them on to {peer})\n" + "\n".join(others))
        if vague:
            out.append("[You vaguely remember (it was a while ago and the details are gone: stay vague and do not make up details)]\n" + "\n".join(vague))
        return "\n".join(out)

    async def _original_words(self, items: list[MemoryItem]) -> str:
        """Attach the most lexically relevant original message quote (plus its preceding line) from the evidence range for recalled memories."""
        out: list[str] = []
        seen: set[int] = set()
        for it in items:
            if len(out) >= ORIGINAL_ITEMS:
                break
            if it.kind not in ("fact", "event", "claim") or not it.source_to_id or it.scope.count(":") != 2:
                continue
            platform, chat_type, chat_id = it.scope.split(":")
            try:  # Search only within the chat where the memory originated
                rows = await self._messages.id_range(max(it.source_from_id, it.source_to_id - 60), it.source_to_id,
                                                     chat=ChatRef(platform, chat_type, chat_id))
            except Exception:
                log.exception("Failed to load original message quotes")
                return ""
            if not rows:
                continue
            g = grams(it.text)
            best = max(range(len(rows)), key=lambda i: similarity(g, grams(rows[i].text)))
            if similarity(g, grams(rows[best].text)) < 0.15:
                continue
            if rows[best].id in seen:
                continue  # Deduplicate when multiple memories select the same original quote
            seen.add(rows[best].id)
            pair = rows[max(0, best - 1): best + 1]
            said = " / ".join(f"{self._me if m.role == 'assistant' else (m.sender_name or 'them')}: {m.text[:150]}"
                              for m in pair).replace("\n", " ")
            out.append(f"- {it.text[:50]}... back then: {said}")
        return "\n".join(out)

    def _about_someone_else(self, it: MemoryItem, msg: InboundMessage, about_speaker: bool) -> bool:
        """Return whether this memory was recorded in another chat about a third party (neither the current speaker nor the character itself)."""
        return (it.scope != msg.chat.key and it.scope != SELF_SCOPE and not about_speaker
                and not it.kind.startswith("claim") and it.subject_name != self._me)

    def _peer_name(self, msg: InboundMessage) -> str:
        if self._is_owner(msg.chat.platform, msg.sender_id):
            return self._owner_title
        return msg.sender_name or "them"

    def _freshness(self, it: MemoryItem, now: datetime) -> float:
        """Compute recall strength with time decay; higher importance decays slower and key facts do not fade.
        Frequent recall slows decay (+30% half-life per recall, up to 4x) to model human memory reinforcement."""
        if it.kind == "fact" and it.importance >= 0.8:
            return 1.0
        age_days = max(0.0, (now - it.created_at).total_seconds() / DAY)
        half_life = self._cfg.half_life_days * (1 + 4 * it.importance) * (1 + 0.3 * min(it.recall_count, 10))
        return max(0.1, 0.5 ** (age_days / half_life))

    # ------------------------------------------------------------------ Consolidation
    async def after_message(self, chat: ChatRef) -> None:
        """Called after saving a message: triggers consolidation once enough messages accumulate or the batch has aged past the threshold."""
        upto = int(await self._state.get(_pointer_key(chat), 0))
        pending = await self._messages.count_since(chat, upto)
        if pending >= self._cfg.consolidate_every:
            await self.consolidate(chat)
        elif pending >= self._cfg.min_batch:
            oldest = await self._messages.since(chat, upto, 1)
            idle = (self._clock.utcnow() - oldest[0].created_at).total_seconds()
            if idle >= self._cfg.idle_hours * 3600:
                await self.consolidate(chat)

    def _own_words_only(self, chat: ChatRef) -> bool:
        return (chat.chat_type == "group" and self._cfg.quiet_groups_own_only
                and chat.chat_id in self._quiet_groups)

    async def _around_own_words(self, chat: ChatRef, batch: list[StoredMessage]) -> list[StoredMessage]:
        """For read-only groups, keep only the surrounding context around each message the character sent and ignore the rest.
        Pulls a few messages before the batch for leading context, and keeps trailing context at the start of this batch if the character spoke near the end of the previous batch."""
        before, after = self._cfg.quiet_before, self._cfg.quiet_after
        prev = await self._messages.before(chat, batch[0].id, before)
        seq = prev + batch
        keep: set[int] = set()
        for i, m in enumerate(seq):
            if m.role == "assistant":
                keep.update(range(max(0, i - before), min(len(seq), i + after + 1)))
        if not any(i >= len(prev) for i in keep):
            return []  # Nothing to consolidate in this batch (including no trailing context from a previous-batch message)
        return [seq[i] for i in sorted(keep)]

    async def consolidate(self, chat: ChatRef) -> int:
        """Consolidate unconsolidated messages in this chat into memories. Returns the count of created or updated memories."""
        if not self._router.has_route(TASK_CONSOLIDATE):
            return 0
        upto = int(await self._state.get(_pointer_key(chat), 0))
        batch = await self._messages.since(chat, upto, self._cfg.consolidate_every * 2)
        if not batch:
            return 0
        pointer_to = batch[-1].id  # Advance the cursor past this batch (including skipped messages in read-only groups)
        if self._own_words_only(chat):
            batch = await self._around_own_words(chat, batch)
            if not batch:
                await self._state.set(_pointer_key(chat), pointer_to, self._clock.utcnow())
                log.info("Read-only group had no character messages; skipping chat=%s", chat.key)
                return 0
        names: dict[str, str] = {}  # Map display names to account IDs to resolve memory subjects
        lines = []
        for m in batch:
            name = self._display_name(chat.platform, m)
            if m.role == "user":
                names.setdefault(name, m.sender_id)
            lines.append(f"#{len(lines) + 1} [{m.created_at.astimezone(self._tz):%m-%d %H:%M}] {name}: {m.text[:900]}")
        prompt = CONSOLIDATE_PROMPT.format(
            place="group chat" if chat.chat_type == "group" else "direct chat",
            me=self._me,
            owner=self._owner_title,
            relation=self._relation or f"{self._owner_title} is the person closest to {self._me}. ",
            max_items=self._cfg.max_items_per_batch,
            transcript="\n".join(lines),
        )
        # Recent self-statements from other chats: prefer earlier statements if this batch contradicts them
        prompt += await self._own_earlier(chat, batch)
        # Pass related existing memories to the model so rephrasings are marked as same rather than duplicated
        # Replace old memories when explicitly corrected by the subject
        owner_chat = chat.chat_type == "private" and self._owner_ids.get(chat.platform) == chat.chat_id
        known: list[MemoryItem] = [] if owner_chat else (await self._memories.claims_in([chat.key], limit=8))[::-1]
        bq = grams(" ".join(m.text for m in batch))
        pool_now = [it for it in await self._memories.candidates(chat.key, limit=400)
                    if it.kind in ("fact", "event") and it.id not in {k.id for k in known}]
        # Include both lexically and semantically similar existing memories for the model to reconcile
        # Semantic search catches paraphrases like "still studying vocab" vs "finished vocab" that lexical matching misses
        said = [m.text[:600] for m in batch if len(m.text.strip()) >= 2]
        sem = await self._closeness(said, pool_now)
        related = sorted(((max(relevance(bq, grams(f"{it.text} {it.keywords}")),
                               1.0 if sem.get(it.id, 0.0) >= KNOWN_SEM else 0.0, ), sem.get(it.id, 0.0), it)
                          for it in pool_now), key=lambda x: (x[0], x[1]), reverse=True)
        known += [it for rel, _, it in related[:8] if rel >= 0.33]  # Corrections often share only a single keyword (e.g., "8am class" -> "10am class")
        # Also pass existing self-facts to avoid storing rephrased duplicates
        his = [m.text[:600] for m in batch if m.role == "assistant" and len(m.text.strip()) >= 2]
        mine_all = await self._memories.self_facts()
        self_sem = await self._closeness(his, mine_all)
        known += sorted((it for it in mine_all if self_sem.get(it.id, 0.0) >= KNOWN_SEM),
                        key=lambda it: self_sem[it.id], reverse=True)[:5]
        # Include recent plans and todos so the model can detect completion even when the original noun is omitted
        recent_cut = self._clock.utcnow() - timedelta(days=3)
        todos = [it for it in pool_now if it.kind == "event" and it.created_at >= recent_cut
                 and _TODO_WORDS.search(it.text) and it.id not in {k.id for k in known}]
        known += todos[:5]
        if known:
            prompt += (
                f"\n---\nThese related things were recorded earlier. If a new item is about the same matter as one of them and nothing has changed "
'(different wording or saying it again counts as the same), add "same": number to it. If the person concerned clearly corrected one of them in this chat '
'(the situation changed, or it was wrong before), add "replaces": number and the old one is dropped. '
'If an earlier plan or to-do ("wants to write the report today") is now finished, because the person said so or it is clear from the chat '
'(first almost done, later gaming), add a new item such as "X finished the report" with "replaces": that number. '
                f"What {self._me} says cannot correct facts about others; but if something about {self._me} itself moved on or changed "
                f"(it was being repaired before, now it is fixed), it may replace {self._me}'s own earlier item.\n"
                + "\n".join(f"{c.id}. {c.text}" for c in known)
            )
        # Pass existing per-topic states so recurring topics are merged and updated in place
        all_threads = await self._memories.episodes([chat.key], limit=300, kind="thread")
        near = sorted(((relevance(bq, grams(f"{t.text} {t.keywords}")), t) for t in all_threads),
                      key=lambda x: x[0], reverse=True)
        offered = all_threads[:4] + [t for rel, t in near[:8] if rel >= 0.33 and t not in all_threads[:4]]
        if offered:
            prompt += ("\n---\nTopics from earlier chats (number. topic: how it stood); in threads, use same with the number for the same matter:\n"
                       + "\n".join(f"{t.id}. {t.text}" for t in offered))
        # In the owner's direct chat, also check if the owner answered any pending verification items
        asking: list[MemoryItem] = []
        if owner_chat:
            asking = await self._memories.pending_claims(self._clock.utcnow() - timedelta(days=CLAIM_DAYS))
            if asking:
                prompt += (
                    f"\n---\nAlso, {self._me} wants to find out from {self._owner_title} whether these things are true. If {self._owner_title} "
                    f"clearly said in the chat above that one of them is true or false, add to the JSON object "
'"verdicts": [{"id": number, "true": true or false}]; leave out those that were not mentioned.\n'
                    + "\n".join(f"{c.id}. {c.text}" for c in asking)
                )
        try:
            result = await self._router.complete(TASK_CONSOLIDATE, [ChatMessage("user", prompt)])
        except AllModelsFailed as e:
            log.warning("Memory consolidation call failed; will retry chat=%s err=%s", chat.key, e)
            return 0  # Keep cursor unchanged so this batch is retried next time

        last = batch[-1]
        summary, topics, items, verdicts = self._parse_full(result.text)
        summary = drop_draw_owed(self.scrub_summary(summary, set(names) | {self._owner_title}), self._me, set(names) | {self._owner_title})
        if chat.chat_type == "group":
            summary = _drop_lewd(summary)  # Exclude NSFW jokes from group chat summaries
        changed = 0
        allowed = {c.id for c in asking}
        for cid, is_true in verdicts:
            if cid in allowed and await self._memories.resolve_claim(
                    cid, is_true, f"{self._owner_title} confirmed that this is true" if is_true else f"{self._owner_title} said this is not true"):
                log.info("Verification resolved memory=%d true=%s", cid, is_true)
                changed += 1
        if summary and any(m.role == "user" for m in batch):
            peer = next((m for m in reversed(batch) if m.role == "user"), last)
            private = chat.chat_type == "private"
            await self._memories.add(
                kind="episode", text=summary, importance=0.5, scope=chat.key,
                subject_id=peer.sender_id if private else "",
                subject_name=self._display_name(chat.platform, peer) if private else "",
                source_from_id=batch[0].id, source_to_id=last.id, created_at=last.created_at, keywords=topics,
            )
            changed += await self._save_threads(chat, batch, _parse_threads(result.text), offered, all_threads,
                                                set(names) | {self._owner_title})
        if items is None:
            log.warning("Failed to parse consolidation output; skipping batch chat=%s", chat.key)
        else:
            existing = await self._memories.candidates(chat.key)
            mine = await self._memories.self_facts()
            same_ok = {c.id for c in known}
            replaceable = {c.id for c in known if c.kind in ("fact", "event")}  # Unverified claims from others are resolved by owner verification, not overwritten here
            self_replaceable = {c.id for c in known if c.kind == "self"}
            old_texts = {c.id: c.text for c in known}
            for it in items:
                about = it["about"]
                # Timestamp each memory using the actual source message time rather than the batch end time
                ref = batch[it["line"] - 1] if 1 <= it["line"] <= len(batch) else last
                kind, scope, pool = it["kind"], chat.key, existing
                if it["same"] in same_ok:  # Ignore repeated mentions of an existing claim without altering its original timestamp or verdict
                    await self._memories.refresh(it["same"], importance=it["importance"], created_at=None,
                                                 source_to_id=last.id, due_on=it["due"])
                    changed += 1
                    continue
                # Reliability tag: skip jokes, hyperbole, and angry remarks; flag uncertain items so they are not recalled as facts
                if it.get("tone") == "joke":
                    continue
                if it.get("tone") == "unsure" and UNSURE_MARK not in it["text"]:
                    it["text"] = f"{it['text']}{UNSURE_MARK}"
                    it["importance"] = min(it["importance"], 0.4)
                if _owes(it["text"], self._me):
                    continue  # Track promised drawings, slides, and documents solely via the work tasks system
                if about != self._me and not it["claim"] and care.kind_of(it["text"], about) == "lasting":
                    kind, it["importance"] = "fact", max(it["importance"], 0.9)  # Always store allergies and dietary restrictions with high priority
                if it["text"].startswith(self._me) and _NAG.search(it["text"]) and not _COMMITMENT.search(it["text"]):
                    continue  # Do not store the character's own nudges or reminders as memories
                # Filter out NSFW group jokes so they are not stored as facts about someone
                if chat.chat_type == "group" and _LEWD.search(it["text"]):
                    continue
                # Do not save transient character states or slip-ups as long-term self-facts
                if about == self._me and _TRANSIENT_SELF.search(it["text"]) and not _COMMITMENT.search(it["text"]):
                    continue
                # Treat non-owner claims about the character's origin, creator, or memory system as unverified until the owner confirms
                # Prevents claims like "Mika said she will upgrade the memory system" from being saved as verified events
                if not self._is_owner(chat.platform, ref.sender_id) and _ABOUT_ME_META.search(it["text"].replace(self._me, "HIM")):
                    it["claim"] = True
                his_line = 1 <= it["line"] <= len(batch) and ref.role == "assistant"  # The model explicitly cited one of the character's own lines as evidence
                if not _COMMITMENT.search(it["text"]) and (
                        (about == self._me and _RECOLLECTION.search(it["text"]))
                        or (his_line and about != self._me)):
                    continue  # Reject the character's own recollections or retellings as evidence since they may be inaccurate
                # Force items phrased with "claimed/pretended/alleged" into unverified claims in case the model mislabels them
                # Except when describing the character's own action (e.g., asking the owner about someone's claim)
                if _CLAIM_WORDS.search(it["text"]) and not (about == self._me and it["text"].startswith(self._me)):
                    it["claim"] = True
                others = any(n and n != self._me and n in it["text"] for n in names)
                if about == self._me and not it["claim"] and others and not _COMMITMENT.search(it["text"]):
                    continue  # How the character reacted to someone is not a stable self-fact and is already covered by summaries
                if about == self._me and not _COMMITMENT.search(it["text"]) and not it["claim"]:
                    # Store character self-facts in a dedicated category recalled across all chats for consistency
                    kind, scope, pool = "self", SELF_SCOPE, mine
                elif it["claim"] and not self._is_owner(chat.platform, ref.sender_id) and not (
                        chat.chat_type == "private" and self._owner_ids.get(chat.platform) == chat.chat_id):
                    kind = "claim"  # Store unilateral third-party claims separately for owner verification instead of as facts
                if (it["replaces"] in replaceable and kind in ("fact", "event") and about != self._me
                        and ref.role != "assistant"):
                    await self._memories.set_active(it["replaces"], False)  # Deactivate superseded memories on subject correction without deleting them
                    if kind == "fact":  # Preserve a note of the previous statement when facts or plans change
                        it["text"] = _with_before(it["text"], old_texts.get(it["replaces"], ""))
                    log.info("Memory corrected old=%d new=%s", it["replaces"], it["text"])
                    pool = [e for e in pool if e.id != it["replaces"]]
                elif it["replaces"] in self_replaceable and kind == "self":
                    # Deactivate outdated self-facts when the character's own situation progresses
                    await self._memories.set_active(it["replaces"], False)
                    it["text"] = _with_before(it["text"], old_texts.get(it["replaces"], ""))
                    log.info("Self-fact updated old=%d new=%s", it["replaces"], it["text"])
                    pool = [e for e in pool if e.id != it["replaces"]]
                g = grams(it["text"])
                dup = next((e for e in pool if similarity(g, grams(e.text)) >= SAME_MEMORY), None)
                if dup is None and kind in ("self", "fact"):
                    dup = await self._same_meaning(it["text"], [e for e in pool if e.kind == kind and (
                        kind == "self" or (e.subject_name == about and about))])
                if dup is not None:
                    await self._memories.refresh(dup.id, importance=it["importance"], created_at=ref.created_at,
                                                 source_to_id=last.id, due_on=it["due"])
                else:
                    await self._memories.add(
                        kind=kind, text=it["text"], importance=it["importance"], scope=scope,
                        subject_id=names.get(about, ""), subject_name=about,
                        source_from_id=batch[0].id, source_to_id=last.id, created_at=ref.created_at,
                        keywords=it["keywords"], due_on=it["due"],
                    )
                changed += 1
        # Flag the peer's overall impression for refresh during sweep (at most once per person per day)
        if chat.chat_type == "private" and any(m.role == "user" for m in batch):
            await self._state.set(f"{IMPRESSION_DUE}{chat.key}", True, self._clock.utcnow())
        # Advance the cursor even on parse failure to avoid repeatedly billing for the same batch
        await self._state.set(_pointer_key(chat), max(pointer_to, last.id), self._clock.utcnow())
        log.info("Memory consolidated chat=%s messages=%d memories=%d", chat.key, len(batch), changed)
        return changed

    async def _own_earlier(self, chat: ChatRef, batch: list[StoredMessage]) -> str:
        """What the character said across all chats in the 8 hours before this batch (excluding this batch).
        Used to stop contradictory lines from being stored in summaries or self-facts."""
        first = batch[0].created_at
        ids = {m.id for m in batch}
        own = [m for m in await self._messages.own_since(first - timedelta(hours=OWN_EARLIER_HOURS), limit=60)
               if m.id not in ids and m.created_at < first]
        if not own:
            return ""
        lines = [f"[{m.created_at.astimezone(self._tz):%m-%d %H:%M}] {m.text[:200].replace(chr(10), ' / ')}"
                 for m in own[-OWN_EARLIER_MAX:]]
        return (f"\n---\nThis is what {self._me} said in all chats in the hours before this one. If something {self._me} says in this chat "
                f"about where {self._me} is, what {self._me} is doing or has done does not fit (already ate earlier, now just back with groceries), "
                f"the earlier version counts and the line in this chat is a slip: leave it out of summary, threads and items.\n" + "\n".join(lines))

    async def _save_threads(self, chat: ChatRef, batch: list[StoredMessage], threads: list[dict],
                            offered: list[MemoryItem], all_threads: list[MemoryItem], names: set[str]) -> int:
        """Upsert per-topic latest state.
        Unlike immutable chat summaries, each topic has one entry that gets merged and rewritten when revisited."""
        last = batch[-1]
        peer = next((m for m in reversed(batch) if m.role == "user"), last)
        private = chat.chat_type == "private"
        by_id = {t.id: t for t in offered}
        by_topic = {_topic_of(t.text): t for t in reversed(all_threads)}  # Pick the most recent entry when topic names collide
        done: set[int] = set()
        n = 0
        for th in threads:
            state = drop_draw_owed(self.scrub_summary(th["state"], names), self._me, names)
            if not state or (chat.chat_type == "group" and _LEWD.search(f"{th['topic']} {state}")):
                continue  # Skip storing NSFW group jokes as topics
            text = f"{th['topic']}: {state}"
            kws = " ".join(x for x in (th["topic"], th["keywords"]) if x)[:300]
            target = by_id.get(th["same"]) or by_topic.get(th["topic"])
            if target is not None and target.id not in done:
                await self._memories.rewrite(target.id, text=text, keywords=kws, created_at=last.created_at,
                                             source_to_id=last.id)
                done.add(target.id)
            else:
                mid = await self._memories.add(
                    kind="thread", text=text, importance=0.5, scope=chat.key,
                    subject_id=peer.sender_id if private else "",
                    subject_name=self._display_name(chat.platform, peer) if private else "",
                    source_from_id=batch[0].id, source_to_id=last.id, created_at=last.created_at, keywords=kws)
                done.add(mid)
            n += 1
        return n

    async def owner_notes(self, keys: list[str]) -> dict[str, list[str]]:
        """Look up what the owner said about specific IPs or ports (e.g., "port 20443 is Robin's"), searching only the owner's direct chat.
        Used by the server check to annotate matching IPs and ports with recalled notes."""
        out: dict[str, list[str]] = {}
        if not keys:
            return out
        scopes = [f"{p}:private:{i}" for p, i in self._owner_ids.items() if i]
        items = [it for it in await self._memories.candidates(scopes[0] if scopes else "", limit=2000)
                 if it.kind in ("fact", "event")] if scopes else []
        for key in keys:
            pat = re.compile(rf"(?<![\d.]){re.escape(key)}(?![\d.])")
            hits = [it.text for it in items if pat.search(it.text)]
            if hits:
                out[key] = hits[:3]
        # Only trust notes from the owner's direct chat when matching server IPs and ports
        return out

    async def remember_seen(self, note: str, query: str) -> None:
        """Store something the character read while browsing so it can be recalled in any chat when on topic."""
        await self._memories.add(
            kind="seen", text=f"{self._me} saw online: {note}"[:360], importance=0.4, scope="self:web",
            subject_id="self", subject_name=self._me, source_from_id=0, source_to_id=0,
            created_at=self._clock.utcnow(), keywords=query[:60])

    def scrub_summary(self, summary: str, others: set[str]) -> str:
        """Remove the character's own recollections from a chat summary.
        Clauses that start with the character's name and contain "does not remember", "nobody", "the other day" and so on are
        dropped, up to the end of the sentence (the following clauses are usually still the character talking). Clauses in
        between that start with someone else's name and are fine themselves stay, and so do promises.
        The prompt already asks for this; the model does not always comply, so this is the safety net."""
        if not summary:
            return summary
        tokens = re.split(r"([,;](?=\s|$)|[.!?](?=\s|$))", summary)
        out: list[str] = []
        dropping = False
        speaker = ""  # a clause without a name belongs to whoever spoke before
        for i in range(0, len(tokens), 2):
            c, sep = tokens[i].strip(), tokens[i + 1] if i + 1 < len(tokens) else ""
            lead = _lead(c)
            by_me = lead.startswith(self._me)
            by_other = not by_me and any(n and lead.startswith(n) for n in others if n != self._me)
            if by_me or by_other:
                speaker = "me" if by_me else "other"
            bad = bool(_SUMMARY_SLIP.search(c)) and not _COMMITMENT.search(c)
            nag = not _COMMITMENT.search(c) and (
                (by_me and bool(_NAG.search(c)))
                or (not by_other and speaker == "me" and bool(_NAG_START.search(c))))
            if (by_me and bad) or nag:
                dropping = True
            elif dropping and (by_me or not by_other or bad):
                pass  # still within what the character said
            else:
                dropping = False
            if not dropping and c:
                out.append(c + sep)
            elif dropping and sep and sep in ".;!?" and out:  # the dropped clause ended the sentence: so does the one before
                out[-1] = out[-1].rstrip(",;") + sep
            if sep and sep in ".;!?":
                dropping = False
        text = " ".join(out).strip(",; ")
        if text and text[-1] not in ".!?":
            text += "."
        return text[0].upper() + text[1:] if len(text) > 1 else ""

    async def sweep(self, limit: int = 2) -> int:
        """Periodic sweep: consolidate chats that have gone idle instead of waiting for the next message.
        Uses idle_minutes for direct chats and idle_hours for group chats, up to limit chats per run."""
        now = self._clock.utcnow()
        done = 0
        for chat, last_id, last_at in await self._messages.active_chats(now - timedelta(days=3)):
            if done >= limit:
                break
            upto = int(await self._state.get(_pointer_key(chat), 0))
            if last_id <= upto:
                continue
            idle_need = self._cfg.idle_minutes * 60 if chat.chat_type == "private" else self._cfg.idle_hours * 3600
            if (now - last_at).total_seconds() < idle_need:
                continue
            if await self._messages.count_since(chat, upto) < self._cfg.min_batch:
                continue
            await self.consolidate(chat)
            done += 1
        # Run maintenance tasks only when no chat was consolidated this cycle (at most one extra model call per sweep)
        if done == 0 and await self._update_one_impression():
            done += 1
        if done == 0 and await self._summarize_yesterday():
            done += 1
        return done

    async def _ask(self, prompt: str) -> str:
        """Single model call for impressions and daily summaries (uses the consolidation route). Returns empty string on failure."""
        if not self._router.has_route(TASK_CONSOLIDATE):
            return ""
        try:
            r = await self._router.complete(TASK_CONSOLIDATE, [ChatMessage("user", prompt)])
        except AllModelsFailed as e:
            log.warning("Memory model call failed err=%s", e)
            return ""
        return r.text.strip().strip("“”\"").strip()

    async def _update_one_impression(self) -> bool:
        """Refresh the impression for at most one recently active peer whose impression is stale (>20 hours old) per sweep."""
        now = self._clock.utcnow()
        for key, due in (await self._state.list_prefix(IMPRESSION_DUE)).items():
            if not due:
                continue
            chat_key = key[len(IMPRESSION_DUE):]
            platform, _, person = chat_key.split(":", 2)
            scope = f"impression:{chat_key}"
            old = await self._memories.single("impression", scope)
            # Update created_at to the refresh timestamp whenever an impression is rewritten
            if old is not None and (now - old.created_at).total_seconds() < IMPRESSION_EVERY_H * 3600:
                continue
            facts = await self._memories.about(person, chat_key, limit=15)
            eps = (await self._memories.episodes([chat_key], limit=5))[::-1]
            if not facts and not eps:
                await self._state.set(key, False, now)
                continue
            if self._is_owner(platform, person):
                name = self._owner_title
            else:
                recent = [m for m in await self._messages.recent(ChatRef(platform, "private", person), 20)
                          if m.role == "user" and m.sender_name]
                name = recent[-1].sender_name if recent else (old.subject_name if old else "them")
            trusted = (f"{name} is {self._me}'s {self._owner_title}; everything {name} says can be trusted, so do not write “claims”."
                       if self._is_owner(platform, person) else
                       f"Write what {name} says about who they are or how they are related to {self._me} as “claims...”; everyday facts about {name} are written normally.")
            text = await self._ask(IMPRESSION_PROMPT.format(
                me=self._me, name=name, old=old.text if old else "(none yet)", trusted=trusted,
                facts="\n".join(f"- {f.text}" for f in facts) or "(nothing)",
                episodes="\n".join(f"- {self._ago(e.created_at)} {e.text}" for e in eps) or "(nothing)"))
            if not text:
                return False  # Retry on the next sweep
            await self._memories.put_single(kind="impression", scope=scope, text=text[:600], subject_id=person,
                                            subject_name=name, created_at=now)
            await self._state.set(key, False, now)
            log.info("Updated person impression who=%s", name)
            return True
        return False

    async def _summarize_yesterday(self) -> bool:
        """Write a summary for yesterday (day boundary at 05:00) if missing. One model call per day; retries after 1 hour on failure."""
        now = self._clock.utcnow()
        day = f"{datetime.strptime(self._local_day(now), '%Y-%m-%d') - timedelta(days=1):%Y-%m-%d}"
        if await self._memories.single("day", f"day:{day}") is not None:
            return False
        if now.timestamp() - self._day_tried.get(day, 0.0) < 3600:
            return False
        self._day_tried[day] = now.timestamp()
        start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=self._tz) + timedelta(hours=DAY_STARTS_AT)
        end = start + timedelta(days=1)
        plan = await self._state.get(f"life.day:{day}")
        blocks = plan.get("blocks", []) if isinstance(plan, dict) else []
        eps = await self._memories.between(("episode",), start, end)
        mine = await self._memories.between(("self",), start, end, limit=10)
        if not blocks and not eps:
            return False  # Skip days with no activity
        names = {}
        for e in eps:
            names[e.id] = self._where(e)
        d = datetime.strptime(day, "%Y-%m-%d")
        text = await self._ask(DAY_PROMPT.format(
            me=self._me, date=f"{d:%B} {d.day}", wd=WEEKDAY[d.weekday()],
            plan="\n".join(f"- {b.get('t', '')} {b.get('do', '')}" for b in blocks) or "(nothing)",
            episodes="\n".join(f"- {names[e.id]}: {e.text}" for e in eps[-12:]) or "(nothing)",
            self_facts="\n".join(f"- {m.text}" for m in mine) or "(nothing)"))
        if not text:
            return False
        await self._memories.put_single(kind="day", scope=f"day:{day}", text=text[:900], subject_id="self",
                                        subject_name=self._me, created_at=start + timedelta(hours=7),
                                        keywords=f"{d:%B} {d.day} {WEEKDAY[d.weekday()]}")
        log.info("Wrote daily summary day=%s", day)
        return True

    def _parse_full(self, raw: str) -> tuple[str, str, list[dict] | None, list[tuple[int, bool]]]:
        """Parse the {"summary", "topics", "items"} format, with fallback support for legacy bare-array output."""
        text = raw.strip()
        start, end = text.find("{"), text.rfind("}")
        lb = text.find("[")
        if start != -1 and end > start and (lb == -1 or start < lb):
            try:
                data = json.loads(text[start: end + 1])
            except ValueError:
                data = None
            if isinstance(data, dict) and ("items" in data or "summary" in data):
                topics = data.get("topics") or []
                items = data.get("items")
                verdicts = []
                for v in data.get("verdicts") or []:
                    if isinstance(v, dict) and isinstance(v.get("true"), bool):
                        try:
                            verdicts.append((int(v["id"]), v["true"]))
                        except (KeyError, TypeError, ValueError):
                            pass
                return (
                    str(data.get("summary") or "").strip()[:700],
                    " ".join(str(k).strip() for k in topics if str(k).strip())[:300] if isinstance(topics, list) else "",
                    self._parse(json.dumps(items if isinstance(items, list) else [], ensure_ascii=False)),
                    verdicts,
                )
        return "", "", self._parse(raw), []

    def _parse(self, raw: str) -> list[dict] | None:
        try:
            data = json.loads(raw[raw.index("["): raw.rindex("]") + 1])
        except ValueError:
            return None
        out: list[dict] = []
        for j in data if isinstance(data, list) else []:
            try:
                text = str(j["text"]).strip()
                if not text:
                    continue
                is_claim = j.get("claim") is True or bool(_CLAIM_WORDS.search(text))
                try:
                    same = int(j.get("same") or 0)
                except (TypeError, ValueError):
                    same = 0
                try:
                    replaces = int(j.get("replaces") or 0)
                except (TypeError, ValueError):
                    replaces = 0
                due = str(j.get("due") or "").strip()
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", due):
                    due = ""
                if j.get("sure") is False and not is_claim:
                    continue  # Skip uncertain facts, but keep third-party claims so they can be verified later
                kws = j.get("keywords") or []
                try:
                    line = int(j.get("line") or 0)
                except (TypeError, ValueError):
                    line = 0
                tone = str(j.get("tone") or "serious").strip()
                out.append({
                    "tone": tone if tone in ("serious", "joke", "unsure") else "serious",
                    "line": line,
                    "same": same,
                    "replaces": replaces,
                    "due": due,
                    "claim": j.get("claim") is True,  # Keyword-based claim promotion runs in consolidate where subject context is available
                    "keywords": " ".join(str(k).strip() for k in kws if str(k).strip())[:300] if isinstance(kws, list) else "",
                    "about": str(j.get("about") or "").strip(),
                    "kind": "fact" if j.get("kind") == "fact" else "event",
                    "text": text[:240],
                    "importance": max(0.0, min(1.0, float(j.get("importance", 0.4)))),
                })
            except (KeyError, TypeError, ValueError):
                continue  # Drop malformed entries without failing the rest of the batch
        return out[: self._cfg.max_items_per_batch]
