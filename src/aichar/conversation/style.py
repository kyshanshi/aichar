"""Makes replies look like texts from a person, not output from an assistant.

- format_problems(): format issues a program can spot by itself (lists, headings, help-desk tone,
  stage directions, too long). They are handed to the draft review.
- polish(): small clean-up right before sending (list markers, bold, trailing full stop, emoji limit).
- lookup_claim() / draw_promise() / recall_claim(): spot claims that may not be true ("just looked it up",
  "I'll draw you one", "I deleted that message").
No model calls here.
"""
from __future__ import annotations

import re

# Assistant tone: people almost never text like this. Better to miss one than to flag normal talk.
_AI_PHRASES = re.compile(
    r"(?i)\bas an? (?:ai|assistant|language model)\b|\bi(?: completely| totally)? understand (?:how you feel|your (?:feelings|frustration|concern))"
    r"|\bi hope (?:this|that) helps\b|\bhow (?:can|may) i (?:help|assist)\b|\bis there anything else i can\b"
    r"|\bfeel free to (?:ask|reach out|let me know)\b|\bi'?m here (?:to help|if you need)\b|\bin (?:summary|conclusion)\b"
    r"|\bit'?s (?:important|worth) (?:to note|noting)\b|\bhere (?:are|is) (?:some|a few|the steps)\b|\bfirstly\b.{0,160}\bsecondly\b"
    r"|\bgreat question\b|\bhappy to (?:help|assist)\b|\bi'?d be happy to\b", re.S)
_FENCE = re.compile(r"^\s*```[\w+-]*\s*$")  # code fences: chat apps do not render them
_LIST_LINE = re.compile(r"^\s*(?:[-*•·]\s+|\d{1,2}[.)]\s+)")
_HEADING = re.compile(r"^\s*#{1,6}\s+")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_STAGE = re.compile(r"(?i)\([^()]{0,30}\b(?:laughs?|sighs?|shrugs?|smiles?|grins?|nods?|waves?|yawns?|blinks?|tilts?|silence|quietly|mutters?)\b[^()]{0,20}\)"
                    r"|(?<!\*)\*[^*\n]{1,40}\*(?!\*)")
_KAOMOJI = re.compile(r"\([^\w\s()]{2,8}\)")
_EMOJI_CHAR = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF]")
_VARIATION = re.compile("[\U0000FE00-\U0000FE0F\U0000200D]")
EMOJI_KEEP = 3  # at most this many emoji per reply


def _limit_emoji(text: str, keep: int = EMOJI_KEEP) -> str:
    """Remove kaomoji and every emoji after the first few."""
    text = _KAOMOJI.sub("", text)
    seen = 0

    def one(m: re.Match) -> str:
        nonlocal seen
        seen += 1
        return m.group(0) if seen <= keep else ""

    text = _EMOJI_CHAR.sub(one, text)
    return text if seen <= keep else _VARIATION.sub("", text)


_QUESTION_END = re.compile(r"(?i)(?:\?|\b(?:right|huh|yeah|or what|or not|or no))\s*$")
# Work words that break the illusion: the character draws its pictures by hand
_OOC_DRAW = re.compile(r"(?i)\b(?:generat(?:e|ed|ing) (?:an? |the |your )?(?:image|picture|pic|drawing)|render(?:ed|ing)?|ai[- ](?:art|image|generated))\b")


def format_problems(reply: str, *, max_chars: int = 1000, own_recent: list[str] | None = None,
                    allow_actions: bool = False) -> list[str]:
    """Format issues that need no understanding, as short notes for the reviewer.
    own_recent: the character's last messages in this chat (oldest first), used to spot question after question."""
    out: list[str] = []
    mine = [t for t in (own_recent or []) if t.strip()][-2:]
    if len(mine) == 2 and all(_QUESTION_END.search(t) for t in mine) and _QUESTION_END.search(reply):
        out.append("the last two messages ended with a question and so does this one, which feels like an interrogation: "
                   "end with a statement instead, react to what they said or share a thought")
    lines = [ln for ln in reply.splitlines() if ln.strip()]
    if sum(1 for ln in lines if _LIST_LINE.match(ln)) >= 2 or any(_HEADING.match(ln) for ln in lines) or _BOLD.search(reply):
        out.append("uses a list, headings or bold text, like a document rather than a text message")
    if _AI_PHRASES.search(reply):
        out.append("sounds like customer support or an assistant")
    if _STAGE.search(reply) and not allow_actions:  # fine when the other person is doing it too
        out.append("contains a stage direction, remove it")
    if _OOC_DRAW.search(reply):
        out.append("talks about generating or rendering a picture; the character draws by hand")
    if len(reply) > max_chars:
        out.append(f"too long (texts are a few sentences, at most {max_chars} characters)")
    return out


# "I looked it up" said without any lookup
_LOOKUP_CLAIM = re.compile(
    r"(?im)(?<!n't )(?<!never )(?<!not )(?:^\s*|\b(?:just |i |i've |i just |i've just |ok |yep |yeah ))(?:looked (?:it|that|this|them) up|looked up|googled|searched|checked (?:online|the (?:forecast|news|site|web|server)))"
    r"|\b(?:it says online|according to the (?:internet|web|forecast|site)|(?:the )?(?:internet|web|forecast|site|article) says|i (?:saw|read) online)")
_PAST = re.compile(r"(?i)\b(?:last time|before|earlier|yesterday|the other day|back then|this morning|last (?:week|night))\b")
# The situation block contains one of these when something really was looked up
EVIDENCE_MARKS = ("[You just checked", "[You just searched", "[You just opened", " saw online: ")


def lookup_claim(text: str) -> str:
    """The words claiming a lookup, or "". "Last time I checked..." is fine."""
    for m in _LOOKUP_CLAIM.finditer(text or ""):
        line = text[text.rfind("\n", 0, m.start()) + 1:].split("\n", 1)[0]
        if not _PAST.search(line):
            return m.group(0).strip()
    return ""


# Promising a picture without having taken on the job
_DRAW_PROMISE = re.compile(
    r"(?i)\bi(?:'ll| will| can|'m gonna| am going to|'m going to|'m about to)(?: go| just| totally)? (?:draw|sketch|paint|doodle)\b"
    r"|\b(?:i'?m|still|busy) (?:drawing|sketching|painting)\b|\blet me (?:draw|sketch|paint|doodle)\b"
    r"|\b(?:drawing|sketch|painting|picture|doodle) (?:is|'s) (?:almost|nearly|not) (?:done|finished|ready)"
    r"|\b(?:send|show) (?:you )?(?:it|the (?:drawing|sketch|painting|picture|doodle))(?: to you)? (?:when|once|as soon as|later|in a bit)\b"
    r"|\bowe you (?:a|that|the) (?:drawing|sketch|painting|picture|doodle)\b")


def draw_promise(text: str) -> str:
    """The words promising a drawing, or ""."""
    m = _DRAW_PROMISE.search(text or "")
    return m.group(0) if m else ""


_RECALL_CLAIM = re.compile(r"(?i)\b(?:i |i've |i just |just )(?:deleted|unsent|took back|recalled|removed) (?:it|that|this|the (?:message|last one)|my (?:last )?message)\b"
                           r"|^\s*(?:deleted|unsent)(?: it| that)?\b(?!\?)")


def recall_claim(text: str) -> str:
    """The line claiming a message was taken back, or ""."""
    return next((ln for ln in (text or "").splitlines() if _RECALL_CLAIM.search(ln)), "")


_LOOK_ASK = re.compile(r"(?i)\bwhat (?:do|does) (?:you|u) look like\b|\bhow do (?:you|u) look\b|\bdescribe (?:yourself|your looks)\b|\byour looks?\b")
_LOOK_PARTS = tuple(re.compile(rf"(?i)\b(?:{p})\b") for p in (
    "hair|fur|bangs", "back", "face|cheeks?|nose", "belly|stomach", "eyes?", "tail", "ears?", "paws?|hands?", "legs?|feet",
    "wear(?:ing)?|clothes|shirt|hoodie|shorts|jacket|jeans|gloves", "tall|short(?! hair)|height|slim|build"))


def trim_look(incoming: str, reply: str, limit: int = 2) -> str:
    """Asked casually what the character looks like, it tends to list everything like a data sheet: keep the first two features.
    Instructions and rewrites did not help, so code counts and cuts. Longer messages that ask for details are left alone."""
    def count(s: str) -> int:
        return sum(bool(p.search(s)) for p in _LOOK_PARTS)

    if len(incoming or "") > 60 or not _LOOK_ASK.search(incoming or "") or count(reply or "") <= limit:
        return reply
    seen = ""
    for piece in re.split(r"(?<=[\n,.;])", reply):
        if count(seen + piece) > limit:
            break
        seen += piece
    return seen.strip(" ,.;\n") or reply.splitlines()[0]


# Chatting about drawings that are no longer owed
_DEAD_TALK = re.compile(r"(?i)\b(?:promised|said i'd)\b[^\n]{0,30}\b(?:draw|sketch|paint|picture)|\b(?:haven't|didn't) (?:finish(?:ed)?|get (?:around )?to|start(?:ed)?)\b[^\n]{0,24}\b(?:draw|sketch|paint|picture)"
                        r"|\bforgot to send (?:you )?(?:the|that) (?:drawing|sketch|painting|picture|doodle)")


def drop_dead_talk(text: str) -> str:
    """Remove lines that bring up drawings nobody is waiting for."""
    return "\n".join(ln for ln in (text or "").splitlines() if not (draw_promise(ln) or _DEAD_TALK.search(ln)))


def drop_dead_thought(note: str) -> str:
    """Same for the notes of the think-first pass: drop sentences about owed drawings, keep the numbering."""
    pic = r"(?:drawing|sketch|painting|picture|doodle)"
    owed = re.compile(rf"(?i)\b(?:owes?|promised)\b[^.;\n]{{0,40}}{pic}|{pic}[^.;\n]{{0,40}}\b(?:not sent|unsent|unfinished|not finished|still owed|not drawn yet)"
                      r"|\bhas not (?:sent|finished) (?:it|the (?:drawing|sketch|painting|picture|doodle))")
    out = []
    for ln in (note or "").splitlines():
        num = re.match(r"^\s*\d+\s*[.)]\s*", ln)
        kept = "".join(p for p in re.split(r"(?<=[.;])(?=\s)", ln[num.end() if num else 0:]) if not owed.search(p))
        if kept.strip() or not ln.strip():
            out.append((num.group(0) if num else "") + (kept.strip() if num else kept))
    return "\n".join(out)


def fake_draw_note(reply: str) -> str:
    return (f"[Rewrite] You were about to send: “{reply[:500]}”\n"
            "But you have not taken on a drawing (or a photo) for them, so nothing would ever arrive and they would wait for nothing. "
            "Do not promise to draw, say you are drawing, or say you will send it. If they want one, have them say what they "
            "would like. Output only the message to send.")


def fake_lookup_note(reply: str) -> str:
    return (f"[Rewrite] You were about to send: “{reply[:500]}”\n"
            "But you did not look anything up this time, so you cannot say “I looked it up”, “I checked” or “it says online”: "
            "that would be made up. If you do not know, say so. If you looked at it in the past, “last time I checked” is fine. "
            "Output only the message to send.")


def polish(reply: str) -> str:
    """Last clean-up before sending. Changes form only, never meaning."""
    lines = []
    code = False
    reply = _limit_emoji(reply)  # counted over the whole reply, not per line
    for ln in reply.splitlines():
        if _FENCE.match(ln):
            code = not code
            continue
        if code:  # keep code as it is, only drop the ``` markers
            if ln.strip():
                lines.append(ln.rstrip())
            continue
        ln = _BOLD.sub(r"\1", ln)
        ln = _HEADING.sub("", _LIST_LINE.sub("", ln)).strip()
        if re.search(r"[^.]\.$", ln) and len(re.findall(r"[.!?](?=\s|$)", ln)) == 1:
            ln = ln[:-1]  # a one-sentence text usually has no full stop
        if ln:
            lines.append(ln)
    return "\n".join(lines)
