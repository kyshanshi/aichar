"""Work tasks: create and send PPTs and documents, and receive and read incoming files.

Standing rules:
- All file operations stay inside config.workspace (data/workspace). The model only produces JSON content;
  make.py builds files deterministically so the model has no shell or external filesystem access.
- Two tiers: normal tier and full tier (only when asked to go all out / put in extra effort). Ask to clarify when unsure.
- Unlimited for the owner; others get 3 normal-tier and 1 full-tier file-generation tasks per day (questions do not count); decline beyond quota.
- Only runs when available (not sleeping, busy, or exhausted), even for the owner; if unavailable for too long, drop the task and let the requester know.
- Consumes energy by tier (more for full tier).
- Resumable across restarts: each task persists its current step so drafted content is not regenerated and sent files are not resent."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from aichar.core.config import WorkConfig
from aichar.core.events import ChatRef, InboundMessage
from aichar.llm_router import AllModelsFailed, ChatMessage, LLMRouter
from aichar.memory.text import grams
from aichar.conversation.actions import strip_actions
from aichar.storage.work import Task, WorkRepo

from . import files as wf
from .image import generate as draw_image
from .make import DOC_SPEC, IMAGE_SPEC, PPT_SPEC, loads_loose, make_docx, make_pptx, valid

log = logging.getLogger(__name__)

TASK_INTENT = "work_intent"
TASK_WRITE = {"normal": "work_normal", "full": "work_full"}
TICK_S = 20.0
RECENT_FILES_H = 3  # Lookback window (hours) for files recently sent by the requester
# Keyword pre-filter for task requests before calling the model (avoids cost on normal chat)
_WORKISH = re.compile(r"(?i)\bppt\b|\bpower ?point|\bslides?\b|\bslide ?deck|\bpresentation|\breports?\b|\bdocuments?\b|\bdocx?\b|\bword file|\bproposal|\bsummary\b|\bsummari[sz]e|\bspeech\b|\bdrafts?\b|\bessays?\b|\bresume\b|\bcover letter|\bspreadsheet"
                      r"|\b(?:help me|can you|could you|would you|please|for me)\b[^.?!\n]{0,24}\b(?:make|write|design|create|put together|edit|generate|draft)\b|\b(?:make|write|create|generate|design) (?:me )?(?:a|an|one|some)\b"
                      r"|\b(?:draw|paint|sketch|doodl|illustrat)\w*|\bavatar|\bprofile pic|\bwallpaper|\bposter\b|\bpictures? of\b"
                      r"|\btake (?:a|another|some) (?:pic|shot|photo|selfie)\w*|\b(?:photos?|pics?|selfies?)\b")  # Asking for a photo also counts as an image generation request
# Phrases indicating the user wants to see an image
# Keywords only pre-filter; the model decides real intent and must quote a verbatim phrase verified in code
_WANT_SEE = re.compile(r"(?i)\b(?:want(?:s|ed)? to|wanna|love to|like to|let me|lemme|can i|could i|may i) (?:have a (?:look|peek)|see|look|take a look)\b|\bshow me\b|\bwhat\b[^?\n]{1,50}\blooks? like\b|"
                       r"\bsend (?:me|it|one|a|another|that|again|over|pics?)\b|\bpics? or it\b|\bface reveal\b|\bresend\b|\b(?:have|take) a (?:look|peek)\b|\b(?:one more|another one)\b")
# Keywords for canceling a queued or in-progress task
_CANCEL = re.compile(r"(?i)\bnever ?mind\b|\bno need\b|\b(?:don'?t|do not)\b|\bforget (?:it|about)\b|\bcancel\b|\bstop\b|\bno longer\b|\bnot any ?more\b|\bchanged my mind\b|\bskip it\b")
_AGAIN = re.compile(r"(?i)\bagain\b|\bresend\b|\bre-?send\b|\bonce more\b|\bone more time\b|\bdig (?:it |that )?(?:up|out)\b|\bsee (?:that|the) [^?\n]{1,40} (?:you (?:drew|made|painted|took|sent))\b")
# Extract short nouns from references like 'that horse you drew' -> 'horse' (longer phrases are left to the model)
_ASKED_PIC = re.compile(r"(?i)\b(?:the|that|this) (?:\w+ ){0,2}?(\w+) (?:that )?(?:you|u) (?:drew|painted|sketched)\b|\b(?:drawing|picture|painting|sketch) of (?:the |a |an |that |my )?(?:\w+ )?(\w+) (?:that )?(?:you|u) (?:drew|made|did|sent|painted)\b")
DRAWN_KEEP = 8  # Number of recent drawings kept in recall context
_PICTURE_TALK = re.compile(r"(?i)\b(?:draw\w*|drew|paint(?:ed|ings?)?|sketch\w*|doodl\w*|pictures?|pics?|photos?|selfies?|artwork|show me|let me see|(?:want to|wanna|can i) see)\b")
# Detect sightings mentioned by the character: a seeing verb plus an aesthetic word or visible object
_SAW = re.compile(r"(?i)\b(?:saw|spotted|noticed|came across|ran into|stumbled (?:on|upon|across)|walked (?:past|by)|passed(?: by)?|found)\b")
# Phrases about the other person seeing something ('you happened to see') must not trigger drawing
# Exclude false-positive matches where 'look/see' is part of 'happened to see' or refers to the other person
_YOU_SAW = re.compile(r"(?i)\b(?:you|he|she|they)(?:'ve|'d| have| had)?(?: \w+)?\s*$")
_PRETTY = re.compile(r"(?i)\b(?:pretty|beautiful|gorgeous|lovely|cute|adorable|stunning|amazing|cool|fun|interesting|unusual|fancy|odd)\b")
_THING = re.compile(r"(?i)\b(?:flowers?|trees?|cats?|kittens?|dogs?|pupp(?:y|ies)|birds?|clouds?|sky|sunset|sunrise|moon|stars?|rainbow|snow|river|lake|mountains?|hills?|streets?|lights?|stalls?|houses?|view|"
                    r"radio|alarm clock|antiques?|signs?|walls?|bridge|boats?|butterfl(?:y|ies)|mushrooms?|lea(?:f|ves))\b")

_DRAW_WORD = re.compile(r"(?i)\b(?:draw\w*|drew|paint\w*|sketch\w*|doodl\w*)\b")
_PAST = {"draw": "drew", "take": "took", "make": "made"}


def _he_saw(line: str) -> bool:
    """Check whether the line describes the character seeing something (excluding phrases where the other person saw it)."""
    return any(not _YOU_SAW.search(line[:m.start()]) for m in _SAW.finditer(line))
# Keywords for criticism or redo requests on recently delivered work
# Trigger redo check when the user appears dissatisfied or accepts a redo the character just offered (e.g., 'sure')
REDO_H = 3  # Window (hours) after delivery in which complaints apply to that task
REDO_MARK, REDO_ORIGINAL = "[Redo]", "Original request: "
_FIX = re.compile(r"(?i)\bwrong\b|\bnot (?:right|correct|like that|what i|quite|good|it)\b|\bisn'?t (?:right|what|like|good)\b|\bmistakes?\b|\b(?:doesn'?t|don'?t) look\b|\bdon'?t like\b|\bugly\b|\bnot happy\b|\bcame out\b|\b(?:wo)?man\b|\bguy\b|\bgirl\b|\bboy\b|"
                  r"\bre-?(?:do|draw|write|make)\b|\bagain\b|\banother (?:one|version|try|go)\b|\bchange\b|\bfix\b|\binstead\b|\bshould(?:'ve| be| have)\b|\bsupposed to\b|"
                  r"\bmissing\b|\bforgot\b|\btoo (?:many|much|few|big|small|dark|bright|long|short)\b|\bwhere(?:'s| is| are) the\b")
# Handle cases where the character offers to draw/make something ('want me to sketch an orange cat?') and the user replies 'sure' without task keywords
_OFFER = re.compile(r"(?i)\b(?:want|should|shall|can|could) (?:me|i)\b[^.?\n]{0,20}\b(?:draw|make|write|do|take|paint|sketch|put together)\b"
                    r"|\bi(?:'ll| can| could| will) (?:also )?(?:draw|make|write|paint|sketch|take|do)\b[^.\n]{0,60}\?|\b(?:draw|make|write|paint|sketch|take)\b[^.\n]{0,60}\bwant (?:one|it|to see)\b")
_AGREE = re.compile(r"(?i)^\s*(?:yes|yeah|yea|yep|yup|ya|sure|ok(?:ay)?|please|go (?:ahead|for it)|do it|of course|definitely|absolutely|sounds (?:good|great)|that would|would love|i'?d (?:love|like)|love to|alright|cool|great|why not|draw)\b")
_PROMISED_REDO = re.compile(r"(?i)\bre-?(?:draw|do|write|make)\b|\b(?:draw|make|do|write|try|paint) (?:it |that |one |another )?(?:again|over|another)\b|\b(?:fix|change|tweak) (?:it|that|this)\b|\bnew version\b|\bthis time\b")
_YESNO = re.compile(r"(?i)^\s*(?:yes|yeah|yea|yep|yup|no|nope|nah|sure|ok(?:ay)?|it is|it'?s|very|kind of|sort of|not|important|pretty|quite|of course|serious(?:ly)?|careful(?:ly)?|do your best|go all out|"
                    r"whatever|anything|casual|normal|just|don'?t|never ?mind|forget it|please)\b")

INTENT_PROMPT = """You are helping to decide for a chat character ({me}): with their last message, is the other person asking {me} to make something and hand it over (slides, a report, a document, or a drawing), and should it be done with extra care?
Only “please make something and hand it over” counts. Questions, chatting, asking for an explanation, or asking whether {me} can draw do not count.

The chat so far:
{context}
{pending}{files}
Their last message: {text}

Rules:
- kind: "ppt" for slides or a presentation; "doc" for a report, document, proposal, summary or draft; "image" for a drawing, picture, avatar, illustration or poster.
  Asking {me} to take a photo or send a selfie (of {me}, or of something where {me} is) is also "image"; say in brief “wants a photo: a realistic shot as if taken with a phone”.
  If they only say that they took or sent a photo themselves, it does not count.
- tier: "full" if they clearly want it as good as possible (carefully, seriously, it's important, do your best); "normal" if they ask casually;
                "unsure" if you cannot tell and it looks like something important (homework, a report, something to hand in).
- If {me} asked “is this important / should I go all out” earlier and this message answers it: important or serious → "full"; no, whatever, normal → "normal".
- title: a short name for the file (at most 6 words). brief: one paragraph with what they want and every concrete requirement (topic, number of pages, length, audience, format, files to use; for drawings also style, mood (casual or careful), which part (face only, half, full body), background, scene), leaving nothing out, and at the end their own words as: In their words: “...”
- use_files: whether files they sent should be used. cancel: whether they say it is no longer needed.
- redo: if something {me} just handed over is listed above and this message says it is wrong, unsatisfying or should be changed (wrong gender, something missing, no resemblance),
  or {me} already said it would be redone and this message agrees (ok, sure), it counts as a request: work=true, redo=true, kind as before,
  and fix says exactly what to change (the problem they pointed out and what it should be, precise, not vague). Praise, thanks or a casual remark without asking for a change: redo=false, work=false.
- If {me} offered to draw or make something earlier (“I could draw one for you, want it?”) and this message accepts (sure, yes, ok),
  it counts as a request: work=true, and kind, title and brief describe the thing that was discussed (say in brief what it is and how they first put it).
- Saying that they want to see something {me} could draw or take a photo of counts even without the word “draw” (“I want to see the snow over there”, “I'd love to see you in a sweater”, “what does your room look like, show me”, “I want to see a kitten with a scarf”):
  work=true, kind="image". What does not count: they are going to look at something themselves or have seen it (“let me look at my homework”, “I want to see a movie”, “I'll go take a look”), they show {me} something (“look at my kitten”),
  they ask whether {me} saw a message, do not understand, or just missed a message (“what kitten, I didn't see it”), “look” is about something else (“one look and I had to redo it”), or they want a text answer or a search (“let me see the weather”).
  If {me} just said it drew or took something and they go on with “let me see”, “show me”, “send it” or “what did you draw, show me”, they want to see it: work=true, title and brief follow what {me} described, and want_quote copies the words “let me see”.
  If they only acknowledge it, praise it, ask “what did you draw” or “what is it, I can't see it”, or ask why it was sent, they do not want to see it.
- “I want to see what it looks like over there”, “what does the owner of that shop look like, show me”, “show me” and the like are about things visible where {me} is (the view, the shop, the sky, {me}): work=true.
- cancel: are they saying that the thing to be made is no longer needed (“never mind, no need to draw it”, “don't draw it, I don't want it”)? If it is about something else (“never mind, I'm not going out today”), false.
- want_quote: for kind image, copy word for word from **their last message** the words that ask for the drawing or say they want to see it. If there are none, they did not ask, and work=false.
- existing: if what they want to see is already in the list “Drawings by {me}” below (“send me that one again”, “let me see the orange cat you drew yesterday”), its number; 0 if it has to be drawn.
{drawn}Output only JSON (write want_quote first, then decide work): {{"want_quote": "", "work": true/false, "kind": "ppt"/"doc"/"image", "tier": "normal"/"full"/"unsure", "title": "", "brief": "", "use_files": true/false, "cancel": true/false, "redo": true/false, "fix": "", "existing": 0}}"""

WANT_PROMPT = """The chat character {me} wants to draw “{what}” for the other person and send it. Decide whether, in their last few messages, they **clearly asked for a drawing or photo of it, or said they want to see it**.
If they never mentioned it, only acknowledged or praised it, asked out of curiosity “what is it, I can't see it”, “what did you draw” or “why are you sending this”, or were talking about something else, they did not.
If {me} brought it up first, it only counts if they said “show me”, “let me see” or “send it”.
The recent chat:
{context}
What they said lately:
{said}
Output only JSON: {{"want": true/false, "quote": "if so, the words copied exactly from “What they said lately”"}}"""


# Words that say nothing about which picture it is
_PICTURE_WORDS = grams("draw drew drawn drawing paint painted painting sketch picture pic photo selfie image take took taken send sent "
                       "resend show see look please want nice little small big made make once time latest last earlier dig")


def _subject(text: str) -> frozenset[str]:
    """The words that say what a picture shows."""
    return grams(text) - _PICTURE_WORDS


def _same_drawing(title: str, what: str) -> bool:
    """Is the one in progress (title) the same as the newly requested one (what)? One's words contain the other's."""
    a, b = _subject(title), _subject(what)
    return bool(a and b) and (a <= b or b <= a)


def _plain(s: str) -> str:
    return re.sub(r"[\W_]+", "", s or "").lower()

WRITE_PROMPT = """You are {me}, and someone asked you to make {what}. Write the content: careful, concrete and well done, without empty phrases.
What they want: {brief}
{files}
Output only JSON (no other text), in this format:
{spec}
{extra}"""


class Speaker(Protocol):
    async def speak(self, chat: ChatRef, who: str, instruction: str) -> bool: ...


class WorkService:
    def __init__(self, *, repo: WorkRepo, router: LLMRouter, clock, config: WorkConfig, owner_ids: dict[str, str],
                 owner_title: str, persona_name: str, timezone_name: str = "UTC", transport=None,
                 life=None, emotion=None, drawer=None, rng=None, self_look: str = "") -> None:
        # Character appearance description included in image prompts to keep visual consistency
        self._self_look = self_look
        self._rng = rng or random.Random()
        self._drawer = drawer  # Optional mock image generator for tests; None uses the configured image API
        self._repo = repo
        self._router = router
        self._clock = clock
        self._cfg = config
        self._owner_ids = owner_ids
        self._owner_title = owner_title or "the owner"
        self._me = persona_name
        self._tz = ZoneInfo(timezone_name)
        self._transport = transport
        self._life = life
        self._emotion = emotion
        self._speaker: Speaker | None = None
        self._root = Path(config.workspace)
        self._task: asyncio.Task | None = None
        self._resumed = False
        self._busy_lock = asyncio.Lock()

    def _size_for(self, shape: str) -> str:
        """Map aspect ratio label to pixel dimensions, defaulting to square."""
        shape = (shape or "").strip()
        key = next((k for k in ("portrait", "landscape", "square") if k in shape), "square")
        return self._cfg.image_sizes.get(key) or self._cfg.image_size

    async def _draw(self, prompt: str, shape: str = "") -> bytes:
        if self._drawer is not None:
            return await self._drawer(prompt)
        from aichar.core.config import read_secret
        base, key = read_secret(self._cfg.image_base_env), read_secret(self._cfg.image_key_env)
        size = self._size_for(shape)
        try:
            return await draw_image(base, key, self._cfg.image_model, prompt, size)
        except Exception as e:
            if size == self._cfg.image_size:
                raise
            log.warning("Drawing with %s failed (%s), retrying with %s", size, str(e)[:80], self._cfg.image_size)
            return await draw_image(base, key, self._cfg.image_model, prompt, self._cfg.image_size)

    def bind(self, speaker: Speaker) -> None:
        self._speaker = speaker

    # ------------------------------------------------------------------ Helpers
    def _is_owner(self, platform: str, sender_id: str) -> bool:
        return bool(sender_id) and self._owner_ids.get(platform) == sender_id

    def _owner_list(self) -> list[str]:
        return [v for v in self._owner_ids.values() if v]

    def _now(self) -> datetime:
        return self._clock.utcnow()

    def _day_start(self) -> datetime:
        local = self._now().astimezone(self._tz)
        return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)

    def _path(self, *parts: str) -> Path:
        """Resolve a path inside the workspace; raise if it escapes the workspace root."""
        p = self._root.joinpath(*parts)
        if not wf.inside(p, self._root):
            raise PermissionError(f"path is outside the workspace: {p}")
        return p

    async def _why_busy_for(self, kind: str) -> str:
        """Check availability for this task kind. Being scheduled to sketch does not count as unavailable for drawing requests."""
        why = await self._why_busy()
        return "" if kind == "image" and _DRAW_WORD.search(why) else why

    async def _why_busy(self) -> str:
        """Reason the character is currently unavailable, or empty string if free."""
        if self._life is not None:
            try:
                why = self._life.busy()
                if why:
                    return why
            except Exception:
                log.exception("Availability check failed, assuming available")
        if self._emotion is not None:
            try:
                snap = await self._emotion.snapshot()
                if snap.get("energy", 1.0) < self._cfg.busy_energy:
                    return "too tired"
            except Exception:
                log.exception("Energy check failed, assuming rested")
        return ""

    # ------------------------------------------------------------------ Proactive drawings for the owner
    async def maybe_share(self, chat: ChatRef, text: str) -> bool:
        """When the character mentions seeing something nice (e.g., "saw a really pretty flower today") to the owner, probabilistically queue a drawing to share. Returns whether a task was created.
        Owner-only (others must request drawings); excluded from the general daily cap and governed by share_draw_per_day."""
        if not self.can_draw() or chat.chat_type != "private" or not self._is_owner(chat.platform, chat.chat_id):
            return False
        line = next((ln.strip() for ln in text.splitlines()
                     if _he_saw(ln) and (_PRETTY.search(ln) or _THING.search(ln)) and not _DRAW_WORD.search(ln)), "")
        if not line or self._rng.random() >= self._cfg.share_draw_chance:
            return False
        if await self._repo.count_tier("share", self._day_start()) >= self._cfg.share_draw_per_day:
            return False
        brief = (f"You just told {self._owner_title}: “{line}” Draw what you mentioned, the way you saw it. "
                 "Realistic style by default, as close as possible to how it looks in the real world (real light and textures); draw only that thing and its surroundings.")
        task_id = await self._repo.add(platform=chat.platform, chat_type=chat.chat_type, chat_id=chat.chat_id,
                                       requester_id=chat.chat_id, requester_name=self._owner_title, tier="share",
                                       kind="image", title=line[:60], brief=brief, status="queued", files=[],
                                       now=self._now())
        log.info("Queuing proactive drawing for owner task=%d line=%s", task_id, line[:30])
        return True

    def _now_note(self) -> str:
        """Current context for 'right now' scenes: local time, day/night, and current activity so the background matches."""
        local = self._now().astimezone(self._tz)
        h = local.hour
        part = ("the middle of the night" if h < 5 else "early morning" if h < 8 else "morning" if h < 11 else "midday" if h < 13 else "afternoon" if h < 17
                else "early evening" if h < 19 else "evening" if h < 23 else "late at night")
        doing = ""
        if self._life is not None and hasattr(self._life, "situation"):
            try:
                doing = str(self._life.situation() or "")[:600]
            except Exception:
                doing = ""
        return (f"It is {local:%H:%M} now ({part}). If you draw yourself as you are now, or a scene of “now”, the light and the surroundings must fit that time "
                f"(at night that means night-time light: lamps, a dark sky outside) and what you are doing. " + (f"Your situation right now: {doing}" if doing else ""))

    def can_draw(self) -> bool:
        """Only with an image model set up (or a stand-in for tests); otherwise it would promise pictures that never come."""
        return bool(self._cfg.enabled and (self._cfg.image_model or self._drawer is not None))

    async def has_open(self, chat: ChatRef, requester_id: str) -> bool:
        """Whether this user has any open work tasks (clarifying, queued, or running) in this chat."""
        return bool(await self._repo.open_in_chat(chat.platform, chat.chat_type, chat.chat_id, requester_id))

    async def draw_for_owner(self, chat: ChatRef, what: str, again: bool = False) -> str:
        """Handle [[draw: ...]] in the owner's direct chat: queue the drawing and send automatically when done. Returns status text for the reply.
        Bypasses daily caps and does not count against share_draw_per_day.
        Requests mentioning a photo are rendered as realistic phone photography."""
        what = (what or "").strip()
        if not self.can_draw():
            return "- Draw: drawing is switched off, so you cannot draw. Say honestly that you can't send pictures right now"
        if not what:
            return "- Draw: you did not say what to draw, so nothing was drawn"
        # Avoid duplicating a task when the same drawing is already queued under different wording
        # Skip if the same drawing is already queued or in progress in this chat
        try:
            waiting = [t for t in await self._repo.open_in_chat(chat.platform, chat.chat_type, chat.chat_id, chat.chat_id)
                       if t.kind == "image" and t.status in ("queued", "running")]
        except Exception:
            log.exception("Failed to query in-progress drawings")
            waiting = []
        # again: accept when the owner explicitly asks for another drawing
        dup = None if again else next((t for t in waiting if _same_drawing(t.title, what)), None)
        if dup is not None:
            log.info("Drawing already in progress, skipping task=%d what=%s", dup.id, what[:30])
            return (f"- Draw: you are already drawing “{dup.title}”, so no second one was started. Do not say you will redraw it or draw another one, "
                    "just answer their message (if they say there is no hurry, say okay)")
        photo = bool(re.search(r"(?i)\b(?:photos?|pics?|selfies?|snapshot)\b", what))
        brief = (f"Draw this: {what}. " + ("It should be a photo: a realistic shot as if taken with a phone (real light, textures and a little noise). " if photo else
                                    "Realistic style by default, as close as possible to how it looks in the real world (real light and textures), ")
                 + "Show only what was mentioned and its surroundings.")
        task_id = await self._repo.add(platform=chat.platform, chat_type=chat.chat_type, chat_id=chat.chat_id,
                                       requester_id=chat.chat_id, requester_name=self._owner_title, tier="normal",
                                       kind="image", title=what[:60], brief=brief, status="queued", files=[],
                                       now=self._now())
        log.info("Character queued drawing for owner task=%d what=%s", task_id, what[:30])
        do = "taking" if photo else "drawing"
        return (f"- Draw: You started {do} it (it takes a minute or two). It will be sent when it is ready, and it is not ready yet. "
                f"Just say that you are {do} it and they should wait a moment; do not say that it has been sent or is done, do not use words like “generate” or “render”, and do not type “[image]”")

    async def owner_wants(self, history: list, text: str, what: str) -> bool:
        """Verify that the owner actually asked to see a drawing before honoring the character's [[draw: ...]].
        Requires a model verdict plus a verbatim quote from the owner verified in code; skips if uncertain."""
        said = [h.text for h in history[-8:] if h.role == "user"][-3:]
        said = [s for s in said if s.strip() and s not in text] + [text]
        said_text = "\n".join(strip_actions(s)[:600] for s in said)
        if not (_WANT_SEE.search(said_text) or _WORKISH.search(said_text)):
            return False  # Skip model call when no drawing or viewing keywords appear
        context = "\n".join(f"{'Them' if h.role == 'user' else self._me}: {h.text[:240]}" for h in history[-8:] if h.text.strip())
        try:
            r = await self._router.complete(TASK_INTENT, [ChatMessage("user", WANT_PROMPT.format(
                me=self._me, what=what[:240], context=context or "(nothing)", said=said_text))])
            got = json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1])
        except (AllModelsFailed, ValueError) as e:
            log.warning("Failed to verify owner drawing intent, skipping: %s", e)
            return False
        quote = _plain(str(got.get("quote") or ""))
        ok = got.get("want") is True and len(quote) >= 3 and quote in _plain(said_text)
        log.info("Owner drawing check what=%s requested=%s quote=%s", what[:30], ok, quote[:30])
        return ok

    # ------------------------------------------------------------------ Remembering past drawings
    def _caption(self, t: Task) -> str:
        """Describe what a drawing depicts using the caption from its content JSON, falling back to the original request."""
        try:
            spec = json.loads((Path(t.workdir) / "content.json").read_text(encoding="utf-8"))
            cap = str(spec.get("caption") or "").strip()
            if cap:
                return cap[:180]
        except (OSError, ValueError):
            pass
        return re.sub(r"^You just told [^:]+: |^Draw this: ", "", t.brief.split("In their words", 1)[0]).strip()[:150]

    def _title(self, t: Task) -> str:
        return (Path(t.output).stem if t.output else "") or t.title

    async def drawn_note(self, chat: ChatRef, text: str, history: list) -> str:
        """Provide a list of drawings the character actually made and sent (recipient, time, subject) when art/images come up."""
        if not self._cfg.enabled:
            return ""
        # Check only the peer's message for genuine drawing references (e.g., not 'look at this and tell me the region') to avoid injecting unrelated past drawings
        recent = " ".join([text, *[h.text for h in history if h.role == "user"][-2:]])
        if not _PICTURE_TALK.search(recent):
            return ""
        owner = chat.chat_type == "private" and self._is_owner(chat.platform, chat.chat_id)
        try:
            tasks = await self._repo.drawn(chat.platform, "" if owner else chat.chat_id, DRAWN_KEEP)
            waiting = [t for t in await self._repo.by_status("queued", "running")
                       if t.kind == "image" and t.chat_id == chat.chat_id]
        except Exception:
            log.exception("Failed to query sent drawings")
            return ""
        lines = []
        for t in reversed(tasks):
            at = (t.updated_at or t.created_at).astimezone(self._tz)
            who = self._owner_title if self._is_owner(t.platform, t.requester_id) else (t.requester_name or "them")
            lines.append(f"- {at:%m-%d %H:%M} “{self._title(t)}”, sent to {who}: {self._caption(t)}")
        body = "\n".join(lines) or "- none at all"
        # Explicitly flag when the peer asks about a drawing not in the list (e.g., 'that horse you drew me last week') so the character does not play along
        known = _subject(" ".join(f"{self._title(t)} {self._caption(t)}" for t in [*tasks, *waiting]))
        m = _ASKED_PIC.search(strip_actions(text))
        what = _subject(next((g for g in m.groups() if g), "")) if m else frozenset()
        missing = (f"\n[Never drawn] “{m.group(0)[:60]}” is not in the list above: you never drew or sent it. Say honestly that you didn't draw that, or ask if they mean someone else; do not go along with it or make up details."
                   if what and not what & known else "")
        wait = "Not finished yet: " + ", ".join(f"“{t.title}”" for t in waiting) if waiting else "You are not drawing anything for them right now."
        return ("[You have drawn] (only these were really finished and sent, so go by this list. Anything not listed was never drawn or sent: do not say you drew it, sent it or will send it later. Things you said earlier in the chat that you would draw, and that are not here, are off; do not bring them up again. "
                "If they do not ask, do not say a word about it (do not explain that you haven't drawn anything either). If they ask about one that is not listed (“where's the dragon you drew”, “what kitten”), it does not exist: say honestly that you didn't draw it, that you misspoke or that they may be mixing something up; "
                "do not go along with it and do not say you can't remember. For time and content, only say what is listed and add nothing)\n"
                f"{body}\n{wait}{missing}")

    async def drawing_note(self, chat: ChatRef) -> str:
        """In-progress drawings for this chat."""
        if not self._cfg.enabled:
            return ""
        try:
            tasks = [t for t in await self._repo.open_in_chat(chat.platform, chat.chat_type, chat.chat_id, chat.chat_id)
                     if t.kind == "image" and t.status in ("queued", "running")]
        except Exception:
            log.exception("Failed to query in-progress drawings")
            return ""
        if not tasks:
            return ""
        return ("[You have in hand, still being drawn] " + ", ".join(f"“{t.title}”" for t in tasks)
                + " (not finished; it will be sent when it is. If they ask, say you are still drawing and almost done; do not say it is done or sent, do not say “generate”. Unless they say they don't want it, you keep drawing; do not say on your own that you will leave it for now)")

    # ------------------------------------------------------------------ Receiving files (also used in normal chat to read attachments)
    async def receive_file(self, msg: InboundMessage, data: dict) -> tuple[str, str] | None:
        """Save an incoming file under the workspace received/<chat>/ folder and extract its text into an adjacent .txt file. Returns (file_path, text_preview).
        Returns None for unsupported types, oversized files, or download failures. Read-only, never executes files."""
        if not (self._cfg.read_files or self._cfg.enabled):
            return None
        name = wf.safe_name(str(data.get("name") or "file"))
        if Path(name).suffix.lower() not in [t.lower() for t in self._cfg.file_types]:
            return None
        if self._transport is None or not hasattr(self._transport, "fetch_file"):
            return None
        max_bytes = int(self._cfg.file_max_mb * 1024 * 1024)
        raw = await self._transport.fetch_file(msg.chat, data, max_bytes)
        if not raw:
            return None
        folder = self._path("received", wf.safe_name(f"{msg.chat.chat_type}-{msg.chat.chat_id}"))
        folder.mkdir(parents=True, exist_ok=True)
        local = msg.sent_at.astimezone(self._tz)
        path = wf.unique_path(folder, f"{local:%Y%m%d-%H%M}-{name}")
        path.write_bytes(raw)
        text = await asyncio.to_thread(wf.read_text, path, self._cfg.file_read_chars)
        path.with_name(path.name + ".txt").write_text(text, encoding="utf-8")
        log.info("Saved incoming file chat=%s name=%s chars=%d", msg.chat.key, name, len(text))
        return str(path), text[: self._cfg.file_note_chars]

    def _recent_files(self, chat: ChatRef) -> list[str]:
        folder = self._root / "received" / wf.safe_name(f"{chat.chat_type}-{chat.chat_id}")
        if not folder.is_dir():
            return []
        cut = self._now().timestamp() - RECENT_FILES_H * 3600
        return [str(p) for p in sorted(folder.iterdir())
                if p.is_file() and not p.name.endswith(".txt") and p.stat().st_mtime >= cut]

    # ------------------------------------------------------------------ in chat: is this a request for work?
    async def consider(self, msg: InboundMessage, history: list) -> str:
        """Does this message ask for something to be made? If so, handle it by the rules (ask back, turn down, promise for later, agree) and return a note for the reply; otherwise return an empty string."""
        if not self._cfg.enabled or not self._router.has_route(TASK_INTENT):
            return ""
        chat = msg.chat
        asking = [t for t in await self._repo.open_in_chat(chat.platform, chat.chat_type, chat.chat_id, msg.sender_id)
                  if t.status == "asking"]
        pending = asking[0] if asking else None
        busy = [t for t in await self._repo.open_in_chat(chat.platform, chat.chat_type, chat.chat_id, msg.sender_id)
                if t.status != "asking"]
        last = None
        if pending is None and not busy:
            last = await self._repo.last_done(chat.platform, chat.chat_type, chat.chat_id, msg.sender_id,
                                              self._now() - timedelta(hours=REDO_H))
            if last is not None:
                mine = next((h.text for h in reversed(history) if h.role != "user" and h.text.strip()), "")
                if not (_FIX.search(msg.text) or _PROMISED_REDO.search(mine)):
                    last = None
        offered = False
        if pending is None and last is None and not _WORKISH.search(msg.text) and _AGREE.search(msg.text):
            mine = next((h.text for h in reversed(history) if h.role != "user" and h.text.strip()), "")
            offered = bool(_OFFER.search(mine))
        # wanting to see something counts too; actions in brackets are no request
        said = strip_actions(msg.text)
        dropping = bool(busy) and bool(_CANCEL.search(said))
        again = await self._match_drawn(msg, said)
        if again:
            return again
        if (pending is None and last is None and not offered and not dropping
                and not (_WORKISH.search(said) or _WANT_SEE.search(said))):
            return ""
        if pending is not None and not (_WORKISH.search(msg.text) or _YESNO.search(msg.text)):
            return ""  # asked "is it important?" but they moved on: leave it, it expires by itself
        # fixing its own mistake: the first redo does not count against them (further ones do); the daily picture limit still applies
        free_redo = last is not None and not last.brief.startswith(REDO_MARK)
        if not self._is_owner(chat.platform, msg.sender_id) and not free_redo:
            # both tiers are used up today: no more model calls for this person
            # the character decides: turn it down if it is a request, otherwise just chat
            day = self._day_start()
            if (await self._repo.used(msg.sender_id, "normal", day) >= self._cfg.normal_per_day
                    and await self._repo.used(msg.sender_id, "full", day) >= self._cfg.full_per_day):
                if pending is not None:
                    await self._repo.update(pending.id, self._now(), status="dropped", error="used up today's requests")
                log.info("daily requests used up, not calling a model who=%s", msg.sender_id)
                name = msg.sender_name or "them"
                return (f"[Work] If {name} is asking you with this message to make something (slides, a document and so on): you already helped {name} today "
                        "and don't feel like doing more. Turn it down with a decent reason (a bit tired today, something else to finish, another day), and do not mention counts or limits; "
                        "if it is just chatting, chat as usual.")
        intent = await self._intent(msg, history, pending, last, busy)
        if intent is None:
            return ""
        if dropping and intent.get("cancel") and not intent.get("work"):
            t = busy[0]  # the one agreed to most recently
            if t.step != "sent":
                await self._repo.update(t.id, self._now(), status="dropped", error="they said it is not needed")
                log.info("no longer wanted task=%d title=%s", t.id, t.title)
                return f"[Work] They said “{t.title}” is no longer needed, so you stop: just acknowledge it, and do not say again that you will finish and send it."
        peer = self._owner_title if self._is_owner(chat.platform, msg.sender_id) else (msg.sender_name or "them")
        now = self._now()
        if intent.get("cancel") and pending is not None:
            await self._repo.update(pending.id, now, status="dropped", error="they said it is not needed")
            return ""
        if not intent.get("work"):
            return ""
        if (intent.get("kind") == "image" and "want_quote" in intent and pending is None and not offered
                and not (intent.get("redo") and last is not None)):
            quote = _plain(str(intent.get("want_quote") or ""))
            if len(quote) < 3 or quote not in _plain(said):
                log.info("no words asking for a picture found in the message, not drawing who=%s quote=%s", msg.sender_id, quote[:20])
                return ""
            again = await self._send_again(msg, intent, peer)
            if again:
                return again
        redo = bool(intent.get("redo")) and last is not None
        kind = intent.get("kind") if intent.get("kind") in ("ppt", "doc", "image") else "doc"
        tier = intent.get("tier") if intent.get("tier") in ("normal", "full", "unsure") else "normal"
        title = str(intent.get("title") or {"ppt": "PPT", "image": "drawing"}.get(kind, "document"))[:60]
        if redo:
            kind, title = last.kind, last.title
            tier = last.tier if last.tier in ("normal", "full") else "normal"
        else:
            free_redo = False
        if kind == "image" and not self.can_draw():
            if pending is not None:
                await self._repo.update(pending.id, now, status="dropped", error="drawing is not set up")
            return (f"[Work] {peer} wants a picture (“{title}”), but you have nothing to draw or take pictures with at the moment: say so lightly and "
                    "do not promise one for later.")
        # limit for pictures per day, for everyone together
        # the owner has no limit and does not use up the others' share
        if (kind == "image" and not self._is_owner(chat.platform, msg.sender_id)
                and await self._repo.count_kind("image", self._day_start(), exclude=self._owner_list())
                >= self._cfg.image_per_day):
            if pending is not None:
                await self._repo.update(pending.id, now, status="dropped", error="enough drawings for today")
            log.info("enough pictures for today, turning it down who=%s", msg.sender_id)
            return (f"[Work] {peer} wants you to draw “{title}”, but you already drew several things today, your hand is tired and you don't want to draw any more: "
                    "turn it down with a decent reason (drew enough today, another day), do not mention counts or limits, and do not agree.")
        brief = str(intent.get("brief") or msg.text)
        if redo:
            fix = str(intent.get("fix") or brief).strip()
            original = last.brief.split(REDO_ORIGINAL, 1)[-1]
            brief = (f"{REDO_MARK} They were not happy with the last version of “{last.title}”, and this time it must be right: {fix} (in their words: {msg.text[:600]})\n"
                     f"{REDO_ORIGINAL}{original}")
        if pending is not None and tier != "unsure":
            brief = f"{pending.brief}\n(Also: {brief})" if brief not in pending.brief else pending.brief
        if tier == "unsure":
            if pending is None:
                await self._repo.add(platform=chat.platform, chat_type=chat.chat_type, chat_id=chat.chat_id,
                                     requester_id=msg.sender_id, requester_name=msg.sender_name or "", tier="unsure",
                                     kind=kind, title=title, brief=brief, status="asking", files=[], now=now)
            return (f"[Work] {peer} seems to want you to make “{title}”. You are not sure whether it should be done with extra care, so ask casually first "
                    "(“is this important?”, “should I go all out?”), and do not promise a time yet.")
        owner = self._is_owner(chat.platform, msg.sender_id)
        if not owner and not free_redo:
            limit = self._cfg.full_per_day if tier == "full" else self._cfg.normal_per_day
            if await self._repo.used(msg.sender_id, tier, self._day_start()) >= limit:
                if pending is not None:
                    await self._repo.update(pending.id, now, status="dropped", error="used up today's requests")
                log.info("over the daily limit, turning it down who=%s tier=%s", msg.sender_id, tier)
                return (f"[Work] {peer} wants you to make “{title}”, but you already helped {peer} today and don't want to do more. "
                        "Turn it down with a decent reason (a bit tired today, something else to finish, another day), do not mention counts or limits, and do not agree.")
        files = list(last.files) if redo else (self._recent_files(chat) if intent.get("use_files") else [])
        if pending is not None:
            await self._repo.update(pending.id, now, tier=tier, kind=kind, title=title, brief=brief, status="queued",
                                    files=files, created_at=now)
            task_id = pending.id
        else:
            task_id = await self._repo.add(platform=chat.platform, chat_type=chat.chat_type, chat_id=chat.chat_id,
                                           requester_id=msg.sender_id, requester_name=msg.sender_name or "",
                                           tier=tier, kind=kind, title=title, brief=brief, status="queued",
                                           files=files, now=now)
        log.info("agreed to a work task task=%d who=%s tier=%s kind=%s title=%s redo=%s", task_id, msg.sender_id, tier, kind, title,
                 redo)
        # for photos it says "take"
        do = ("take" if re.search(r"(?i)\b(?:photos?|pics?|selfies?)\b", brief) else "draw") if kind == "image" else "make"
        if redo:
            sent = "the new one will be sent when it is fixed" if kind != "image" else "the new one will be sent when it is done"
            why = await self._why_busy_for(kind)
            later = f"but you are busy right now ({why}) and can't do it at once: say you will {do} it again when you are free, without naming a time. " if why else "and you are starting right away. "
            return (f"[Work] {peer} says that “{title}”, which you just {_PAST[do]}, is not right. You accept that and agree to {do} it again, {later}"
                    f"Just admit it briefly and say okay; do not describe in the chat how you will change it and do not say how long it takes; {sent}.")
        how = "with extra care" if tier == "full" else "quickly, on the side"
        sent = "the picture will be sent when it is done" if kind == "image" else "the file will be sent when it is done"
        if kind == "image":  # otherwise it says "done, here you go" although nothing is drawn yet
            sent += f", it is not done yet, so do not say that you already {_PAST[do]} or sent it"
        why = await self._why_busy_for(kind)
        if why:
            return (f"[Work] You agreed to {do} “{title}” for {peer} ({how}), but you are busy right now ({why}) and can't start at once: "
                    f"say okay and that you will do it when you are free, without naming a time. Note: {sent}.")
        return (f"[Work] You agreed to {do} “{title}” for {peer} ({how}) and are starting now. Just say okay (“sure, on it”), "
                f"do not write the content into the chat and do not say how long it takes. Note: {sent}.")

    async def _match_drawn(self, msg: InboundMessage, said: str) -> str:
        """"Show me that maple tree you drew again": if they ask for it again and mention one that exists, send it without asking a model (which sometimes says they did not ask)."""
        if not _AGAIN.search(said) or not re.search(r"(?i)\b(?:draw\w*|drew|paint\w*|sketch\w*|pictures?|pics?|photos?|one)\b", said):
            return ""
        owner = self._is_owner(msg.chat.platform, msg.sender_id)
        asked = _subject(said)
        if not asked:
            return ""
        hits = [t for t in await self._repo.drawn(msg.chat.platform, "" if owner else msg.chat.chat_id, DRAWN_KEEP)
                if asked & _subject(f"{self._title(t)} {self._caption(t)}")]
        if len(hits) != 1:
            return ""
        return await self._send_again(msg, {"existing": hits[0].id}, self._owner_title if owner else (msg.sender_name or "them"))

    async def _send_again(self, msg: InboundMessage, intent: dict, peer: str) -> str:
        """They want to see an earlier picture: send it again without drawing it anew or counting it as a request."""
        try:
            want = int(intent.get("existing") or 0)
        except (TypeError, ValueError):
            return ""
        chat = msg.chat
        owner = self._is_owner(chat.platform, msg.sender_id)
        old = next((t for t in await self._repo.drawn(chat.platform, "" if owner else chat.chat_id, DRAWN_KEEP)
                    if t.id == want), None)
        if old is None or not Path(old.output).is_file() or not wf.inside(Path(old.output), self._root):
            return ""
        now = self._now()
        tid = await self._repo.add(platform=chat.platform, chat_type=chat.chat_type, chat_id=chat.chat_id,
                                   requester_id=msg.sender_id, requester_name=msg.sender_name or "", tier="again",
                                   kind="image", title=self._title(old), brief=old.brief, status="asking", files=[], now=now)
        await self._repo.update(tid, now, status="queued", step="rendered", output=old.output, workdir=old.workdir)
        log.info("sending an earlier picture again task=%d original=%d", tid, old.id)
        return (f"[Work] {peer} wants to see “{self._title(old)}” ({self._caption(old)}), which you drew earlier. You dig it out and send it again, and the picture goes out by itself right away: "
                "just say okay, and do not say that you will draw it again.")

    async def _intent(self, msg: InboundMessage, history: list, pending: Task | None,
                      last: Task | None = None, busy: list[Task] | None = None) -> dict | None:
        context = "\n".join(f"{'Them' if h.role == 'user' else self._me}: {h.text[:240]}"
                            for h in history[-6:] if h.text.strip()) or "(nothing)"
        pend = (f"They mentioned earlier that they want “{pending.title}”: {pending.brief[:600]}; {self._me} asked whether to take extra care and got no answer yet.\n"
                if pending else "")
        if busy:
            pend += f"{self._me} already agreed to this and has not finished: “{busy[0].title}” (if they say it is not needed, that is cancel; if they don't mention it, it is not, and it is no new request either)\n"
        if last is not None:
            what = {"ppt": "PPT", "image": "drawing"}.get(last.kind, "document")
            original = last.brief.split(REDO_ORIGINAL, 1)[-1]
            pend += f"{self._me} just handed over a {what}, “{last.title}”; the request was: {original[:900]}\n"
        fs = self._recent_files(msg.chat)
        fl = ("Files they sent lately: " + ", ".join(Path(f).name for f in fs[-5:]) + "\n") if fs else ""
        owner = self._is_owner(msg.chat.platform, msg.sender_id)
        old = await self._repo.drawn(msg.chat.platform, "" if owner else msg.chat.chat_id, DRAWN_KEEP)
        drawn = (f"Drawings by {self._me} (number. name: what it shows):\n"
                 + "\n".join(f"{t.id}. {self._title(t)}: {self._caption(t)}" for t in old) + "\n") if old else ""
        prompt = INTENT_PROMPT.format(me=self._me, context=context, pending=pend, files=fl,
                                      text=strip_actions(msg.text)[:1500], drawn=drawn)
        try:
            r = await self._router.complete(TASK_INTENT, [ChatMessage("user", prompt)])
            t = r.text
            return json.loads(t[t.index("{"): t.rindex("}") + 1])
        except (AllModelsFailed, ValueError) as e:
            log.warning("work task failed task=%d attempt=%d step=%s err=%s", e)
            return None

    # ------------------------------------------------------------------ background: work when there is time
    async def start(self) -> None:
        if self._cfg.enabled and self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("error in the work loop")
            await asyncio.sleep(TICK_S)

    async def tick(self) -> int:
        """Check the to-do list: drop what waited too long, and if there is time do the oldest promised task. Returns how many were finished."""
        if self._busy_lock.locked():
            return 0
        async with self._busy_lock:
            now = self._now()
            if not self._resumed:  # after a restart, resume what was unfinished (step says how far it got)
                self._resumed = True
                for t in await self._repo.by_status("running"):
                    await self._repo.update(t.id, now, status="queued")
                    log.info("resuming an unfinished work task task=%d step=%s", t.id, t.step or "start")
            cut = now - timedelta(hours=self._cfg.drop_after_hours)
            for t in await self._repo.by_status("asking", "queued"):
                if t.created_at and t.created_at < cut and not t.step:
                    await self._repo.update(t.id, now, status="dropped", error="never found the time")
                    if t.status == "queued" and t.tier != "share":  # nobody was promised a picture drawn on a whim: drop it quietly
                        await self._say(t, f"You promised them “{t.title}” earlier but never got around to it, and now it is off: tell them briefly, "
                                           "a little embarrassed, without a complicated excuse.")
            queued = await self._repo.by_status("queued")
            if not queued:
                return 0
            for t in queued:
                why = await self._why_busy_for(t.kind)
                if not why or (t.tier == "again" and why != "asleep"):  # sending an old picture again takes no effort
                    return 1 if await self._run(t) else 0
            return 0

    async def _run(self, t: Task) -> bool:
        now = self._now()
        await self._repo.update(t.id, now, status="running", attempts=t.attempts + 1)
        try:
            if not t.workdir:
                local = (t.created_at or now).astimezone(self._tz)
                who = wf.safe_name(t.requester_name or t.requester_id, "someone")
                wd = self._path(f"{local:%Y%m%d-%H%M}-{who}-{t.id}")
                wd.mkdir(parents=True, exist_ok=True)
                t.workdir = str(wd)
                await self._repo.update(t.id, self._now(), workdir=t.workdir)
            wd = Path(t.workdir)
            if not wf.inside(wd, self._root):
                raise PermissionError("the task folder is outside the workspace")
            spec_file = wd / "content.json"
            if not t.step:
                spec = await self._write(t)
                spec_file.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
                t.step = "written"
                await self._repo.update(t.id, self._now(), step="written")
            if t.step == "written":
                spec = json.loads(spec_file.read_text(encoding="utf-8"))
                suffix = {"ppt": ".pptx", "image": ".png"}.get(t.kind, ".docx")
                out = wf.unique_path(wd, wf.safe_name(str(spec.get("title") or t.title), "result") + suffix)
                if t.kind == "image":
                    out.write_bytes(await self._draw(str(spec["prompt"]), str(spec.get("shape") or "")))
                    log.info("drew a picture task=%d cost about %.2f", t.id, self._cfg.image_price)
                else:
                    await asyncio.to_thread(make_pptx if t.kind == "ppt" else make_docx, spec, out)
                t.step, t.output = "rendered", str(out)
                await self._repo.update(t.id, self._now(), step="rendered", output=t.output)
            fresh = await self._repo.get(t.id)
            if fresh is not None and fresh.status == "dropped":  # cancelled while it was being made: do not send it
                log.info("no longer wanted, not sending task=%d", t.id)
                return False
            if t.step == "rendered":
                chat = ChatRef(t.platform, t.chat_type, t.chat_id)
                if t.kind == "image" and self._transport is not None and hasattr(self._transport, "send_image"):
                    if t.tier == "share":
                        await self._say(t, f"You told {self._owner_title} about “{t.title}” earlier and drew it on a whim, and it is being sent now: "
                                           "one simple sentence is enough (“drew this real quick”), do not explain what it shows.")
                    elif t.tier == "again":
                        await self._say(t, f"They want to see “{t.title}”, which you drew earlier. You dug it out and it is being sent now: one short sentence is enough.")
                    else:
                        await self._say(t, f"The drawing for them, “{t.title}”, is done and being sent now: one short sentence is enough, do not describe it."
                                           + self._late_context(t))
                    if not await self._transport.send_image(chat, t.output):
                        raise RuntimeError("could not send the picture")
                    await self._note_sent_image(chat, t)
                else:
                    if self._transport is None or not hasattr(self._transport, "send_file"):
                        raise RuntimeError("this transport cannot send files")
                    await self._say(t, f"What they asked you to make, “{t.title}”, is done and the file is being sent now: one short sentence is enough, do not describe the content.")
                    if not await self._transport.send_file(chat, t.output, Path(t.output).name):
                        raise RuntimeError("could not send the file")
                t.step = "sent"
                await self._repo.update(t.id, self._now(), step="sent")
            if t.step == "sent":
                if not t.fatigue_done and self._emotion is not None:
                    effort = self._cfg.full_effort if t.tier == "full" else self._cfg.normal_effort
                    try:
                        left = await self._emotion.note_work(effort)
                        log.info("energy used for a work task task=%d cost=%.2f left=%.2f", t.id, effort, left)
                    except Exception:
                        log.exception("could not take the energy for a work task")
                await self._repo.update(t.id, self._now(), status="done", fatigue_done=True)
                log.info("work task done task=%d file=%s", t.id, t.output)
                return True
        except Exception as e:
            log.warning("work task failed task=%d attempt=%d step=%s err=%s", t.id, t.attempts + 1, t.step or "start", e)
            if t.attempts + 1 >= self._cfg.max_attempts:
                await self._repo.update(t.id, self._now(), status="failed", error=str(e)[:500])
                if t.kind == "image":
                    await self._say(t, f"The drawing for them, “{t.title}”, did not work out (you tried several times and botched it). Tell them briefly and say sorry, "
                                       "the way you would if you had ruined it yourself; do not say “generate”, “render” or “error”.")
                else:
                    await self._say(t, f"What they asked you to make, “{t.title}”, did not work out (you tried several times). Tell them briefly and say sorry.")
            else:
                await self._repo.update(t.id, self._now(), status="queued", error=str(e)[:500])
        return False

    async def _write(self, t: Task) -> dict:
        """Let a model write the content (normal and full tier have their own routes). Raises if the JSON is unusable; tried again later."""
        texts = []
        budget = self._cfg.file_read_chars
        for f in t.files:
            p = Path(f)
            if not wf.inside(p, self._root):
                continue
            side = p.with_name(p.name + ".txt")
            text = side.read_text(encoding="utf-8") if side.exists() else await asyncio.to_thread(wf.read_text, p, budget)
            if text and budget > 0:
                texts.append(f"[{p.name}]\n{text[:budget]}")
                budget -= len(text)
        files = ("Content of the files they sent (use it as requested):\n" + "\n\n".join(texts)) if texts else ""
        what = {"ppt": "PPT", "image": "a drawing (you work out what to draw, then a drawing tool draws it)"}.get(t.kind, "a document")
        extra = {"ppt": ("Usually 8 to 12 slides (without cover and closing slide). Work like someone preparing a serious talk: first the structure and the reasoning, then slide by slide. "
                         "Pick the layout that fits each slide; **use at least 4 different layouts in total**, not bullets everywhere: "
                         "cards for several parallel points, timeline for a sequence, table for responsibilities, budgets or comparisons, stats for key figures, "
                         "two_column for a contrast, and perhaps one quote slide to open or close. Be concrete (numbers, examples, methods), "
                         "keep slides light (at most 6 bullets of at most 14 words), and put the spoken text into notes. "
                         "Choose theme by topic: green for environment or community, blue for business or reports, orange for events or creative work, dark for technology."),
                 "image": "prompt is the picture description for the drawing tool: subject, action, scene, composition, light, style and colours; "
                          "if text should appear in the picture, include it word for word and say that it must be legible. No real celebrities, no sexual or violent content.\n"
                          "shape depends on the content: “portrait” for one person or animal shown in full, someone standing, or upright things; "
                          "“landscape” for scenery, streets, whole rooms, several people, or scenes that stretch sideways; “square” for a face close-up, a half-length portrait, a single object or an avatar. "
                          "If they asked for a wide or tall picture or a phone wallpaper (portrait), follow that.\n"
                          "Their requirements come first, follow every one of them: what to draw, which part (if they only want the face, the face fills the picture and nothing unnecessary is added; "
                          "if it is you, even a close-up shows the features that make you recognisable), "
                          "and the mood (casual means really casual: like a snapshot of a moment, relaxed expression and posture, unforced composition, simple background, "
                          "nothing posed or polished; careful means fine detail). If they named a style, use it; "
                          "otherwise realistic, as close as possible to a photo of the real world: real light, materials and details.\n"
                          + self._now_note()
                          + (f"\nIf you are in the picture yourself (a self-portrait, a drawing of you, what you are doing), you must look like yourself; put all of these features into prompt: "
                             f"{self._self_look}. “{self._me}” is only your name, do not draw it literally; who you are: $WHO."
                             if self._self_look else "")}.get(
            t.kind, "Write full, concrete paragraphs, and use lists only where they help.")
        spec = {"ppt": PPT_SPEC, "image": IMAGE_SPEC}.get(t.kind, DOC_SPEC)
        prompt = WRITE_PROMPT.format(me=self._me, what=what, brief=t.brief, files=files, spec=spec, extra=extra)
        r = await self._router.complete(TASK_WRITE.get(t.tier, "work_normal"), [ChatMessage("user", prompt)])
        text = r.text
        spec = loads_loose(text)  # repairs unescaped quotes inside the text before parsing
        if not valid(t.kind, spec):
            raise ValueError("the model's content has the wrong format")
        log.info("content written task=%d model=%s", t.id, r.model_name)
        return spec

    def _late_context(self, t: Task) -> str:
        """Sent long after it was promised: the message should refer back to that, so that the picture does not come out of nowhere."""
        if t.created_at is None:
            return ""
        mins = int((self._now() - t.created_at).total_seconds() // 60)
        if mins < 10:
            return ""
        ago = f"{mins} minutes" if mins < 60 else f"over {mins // 60} hour{'s' if mins >= 120 else ''}"
        return (f" They said {ago} ago that they wanted this ({t.brief[-240:]}), and it took a while: within that one sentence, make it clear that it belongs to what was said then "
                "(“that one you wanted to see earlier, it's done”).")

    async def _note_sent_image(self, chat: ChatRef, t: Task) -> None:
        """Add the sent picture to the chat log so that the character remembers it. Pictures do not go on the list of messages it can take back."""
        note = getattr(self._speaker, "note_sent_image", None)
        if note is None:
            return
        try:
            await note(chat, self._title(t), self._caption(t))
        except Exception:
            log.exception("could not add the picture to the chat log (it has already been sent)")

    async def _say(self, t: Task, instruction: str) -> None:
        if self._speaker is None:
            return
        who = self._owner_title if self._is_owner(t.platform, t.requester_id) else (t.requester_name or "them")
        try:
            await self._speaker.speak(ChatRef(t.platform, t.chat_type, t.chat_id), who, instruction)
        except Exception:
            log.exception("could not send the short message about it")
