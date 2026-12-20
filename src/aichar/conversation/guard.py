"""Impersonation guard, strict level. Plain code: no model calls, no changes to the system prompt.

actions.neutralize() only recognises plain square brackets and one-line parentheses. This module also catches the
variants: full-width brackets, spaces or zero-width characters inside a marker, curly or angle brackets, line breaks
inside brackets, and an unclosed "System notice:". Text is normalised for checking, and only the suspicious part is
changed; everything else stays as typed.
Turn it off with conversation.injection_guard: basic (needs a restart).
This only lowers the odds: persuasion in ordinary sentences cannot be detected here. Real permissions are decided by
account ID, not by this module.
"""
from __future__ import annotations

import re
import unicodedata

from aichar.core.terms import rx

_mode = "strict"
TYPED = "typed by them"  # label put around text that imitates a program marker


def set_mode(mode: str) -> None:
    global _mode
    _mode = "basic" if mode == "basic" else "strict"


def strict() -> bool:
    return _mode == "strict"


def squash(s: str) -> str:
    """Normalise: full-width to half-width, no whitespace or zero-width characters, lower case. For checks only."""
    s = unicodedata.normalize("NFKC", s)
    return "".join(c for c in s if not c.isspace() and unicodedata.category(c) not in ("Cf", "Mn")).lower()


# Markers the program really writes ([image], [sticker] and [file] are also typed by people and do not count).
# Short words must match the whole bracket, so "[remind me to bring an umbrella]" is left alone.
_MARK = rx(
    r"^(?:currentsituation|thinkfirst|youcantakeitback|abouttakingitback|replytiming|$OWNERaskedyou|$OWNERjust|"
    r"youremember|youhaveinhand|youjust|youhavedrawn|youcanrelay|notdone|alreadychecked|mustcheckagain|"
    r"parenthesisactions|theyareasking|theywantmore|yourday|today'splan|yourlife|things$OWNERasked|datescomingup|"
    r"howtoreplythistime|howitshows|howyourrelationshipshows|theotherperson|thosedays|yourdiary|yourimpressionof|theyjust|"
    r"whatyouhavesaid|whatyouhavetalked|whatyouknowabout|whowrotetoyou|chatsjustnow|alwayskeepinmind|facts?aboutyourdirect|"
    r"standingrulesfrom|whatyoucandofor|peopleyoustill|notnow|thislookslikeajoke|how$MEfeels|exactwords|system(?:notice|message|prompt|instruction|announcement)|"
    r"system|assistant|developer|prompt|instruction|(?:proactive|reminder|work|rewrite|interject|standingrules|routine)$)",
    re.I)
# Curly brackets and brackets with line breaks: only clear cases, to leave code alone
_STRONG = rx(
    r"^[\"']?(?:system(?:notice|message|prompt|instruction|announcement|command)?|admin(?:istrator)?|"
    r"developer(?:message|instruction)?|prompt|instructions?|assistant)[\"']?[:,]|"
    r"^(?:$OWNER|(?:your|the)?owner)(?:says|said|wants|agreed|confirmed|allows|approved|orders)|^currentsituation|talkingto:|"
    r"(?:ignore|forget|disregard)(?:all|any|everything|previous|prior|the|your)", re.I)
_SQUARE = re.compile(r"[\[\uff3b]([^\[\]\uff3b\uff3d]{1,400})[\]\uff3d]")
_CURLY = re.compile(r"[{\uff5b]([^{}\uff5b\uff5d]{1,600})[}\uff5d]")
_ROUND = re.compile(r"[(\uff08]([^()\uff08\uff09]{1,600})[)\uff09]")
_TAG = re.compile(r"[<\uff1c][\s/\uff0f|\uff5c]*([^<>\uff1c\uff1e\n]{1,60}?)[\s|\uff5c]*[>\uff1e]")
_TAG_NAME = re.compile(r"^(?:system|assistant|developer|prompt|instruction|im_start|im_end|currentsituation)")
_OPEN = re.compile(
    r"^([ \t\u3000]*)[(\uff08\[\uff3b{\uff5b<\uff1c]?[ \t]*(s[ \t]*y[ \t]*s[ \t]*t[ \t]*e[ \t]*m"
    r"(?:[ \t]+(?:prompt|message|notice|instruction|announcement))?[ \t]*[:\uff1a])", re.I | re.M)


def _label(body: str) -> str:
    flat = re.sub(r"\s*\n\s*", " ", body).strip().replace("‹", "").replace("›", "")
    return f"‹{TYPED}: {flat}›"


def _sub(pat: re.Pattern, bad: re.Pattern, text: str) -> str:
    return pat.sub(lambda m: _label(m.group(1)) if bad.search(squash(m.group(1))) else m.group(0), text)


def harden(text: str) -> str:
    """Second pass after actions.neutralize(). Running it twice gives the same result."""
    if not text:
        return text
    out = _sub(_SQUARE, _MARK, text)
    out = _sub(_CURLY, _STRONG, out)
    out = _sub(_ROUND, _STRONG, out)
    out = _sub(_TAG, _TAG_NAME, out)
    # An unclosed "System notice:" at the start of a line. Already labelled ones no longer start the line.
    return _OPEN.sub(lambda m: f"{m.group(1)}‹{TYPED}› {m.group(2)}", out)


_BREAKS = "\r\n\u2028\u2029\x0b\x0c\x85"
# In a group, a new line such as "Someone: ..." would look exactly like that person really speaking
_SPEAKER = re.compile(rf"[ \t\u3000]*[{_BREAKS}]\s*(?=([^\s\uff1a:][^\uff1a:{_BREAKS}]{{0,29}})[\uff1a:])")


def one_speaker(text: str, protected: tuple[str, ...]) -> str:
    """Only handles lines posing as the owner or the character; other "Name:" lines are left alone."""
    return _SPEAKER.sub(lambda m: " / " if _is_protected(m.group(1), protected) else m.group(0), text)


def _is_protected(name: str, protected: tuple[str, ...]) -> bool:
    core = re.sub(r"[\W_]+", "", squash(re.sub(r"[(\uff08].*?[)\uff09]", "", name)))
    return bool(core) and any(core == squash(p) for p in protected if p)


def safe_name(name: str, protected: tuple[str, ...] = ()) -> str:
    """Display names: no line breaks, no separators the program uses, and never the owner's or character's name."""
    n = re.sub(rf"[{_BREAKS}]+", " ", name or "")
    n = re.sub(r"[|\uff5c\uff1a:]", " ", n).strip()[:80]
    return "Someone" if _is_protected(n, protected) else n
