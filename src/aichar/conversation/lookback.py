"""Post-send lookback: check whether a just-sent message (before the user replies) contains an error that should be recalled.

Standing rule from the owner: once the user replies, they have seen it so recall is forbidden; images are never recalled. Thus recalling on the next turn is never allowed -- the only valid window is right after sending while the user has not replied yet. When set to self_recall: log, evaluates and logs without recalling.
Only runs when the message contains checkable facts (location, activity, numbers, names, dates); skipped for casual chat to save cost."""
from __future__ import annotations

import json
import re
from aichar.core.terms import rx

PROMPT = """The chat character "{me}" just sent a message to {who}, who has not answered yet. Decide whether it contains a **hard mistake** that a person would fix by deleting the message at once and sending it again.
It is now {now}.
What {me} knows:
{material}
Recent chat (time, speaker: words):
{chat}
{me} just sent: {sent}

Only these are hard mistakes:
- fact: it contradicts something already settled in the chat above (a number, date, name, subject, kind of animal, where someone is or what they are doing), and there was not enough time for it to change.
  For example saying "I'm home, didn't go out" a minute ago and "just finished eating out" now. After an hour or more, where someone is, what they do and how tired they are change naturally; that does not count.
- wrong person: the message was clearly meant for someone else (it takes {who} for another person).
- common knowledge: an obviously wrong number or date (there is no November 31).
Not hard mistakes: bad mood, coldness, short or careless wording, something that could be said better, jokes, guesses ("ninety?"), rough numbers ("around 8800"),
opinions, missing the point, regretting it, things not listed above that {me} may well know. If in doubt, it is fine.
{who_note}
Output only JSON: {{"wrong": true/false, "kind": "fact/wrong person/common knowledge", "quote": "the wrong words, copied exactly from the message just sent", "against": "the line above it contradicts (copy it; for common knowledge, the correct value)", "correct": "the corrected message to send, one or two sentences, in {me}'s voice"}}"""

_CHECKABLE = rx(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|dozen|hundred)\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:today|tonight|tomorrow|yesterday)\b"
                r"|\bi(?:'m| am) (?:at|in|on|by|out|home|back)\b|\bjust (?:got|ate|had|woke|left|came|finished)\b|\b(?:home|outside|went out)\b|\b$OWNER\b|\b(?:english|math|physics|cat|dog|called|named)\b", re.I)


def worth(text: str, chat_text: str = "") -> bool:
    """Return whether the message contains checkable facts; skip lookback if not."""
    return len(re.sub(r"\s", "", text or "")) >= 2 and bool(_CHECKABLE.search(text))


def build_prompt(*, me: str, who: str, owner: str, is_owner: bool, now: str, material: str, chat: str, sent: str) -> str:
    note = (f"You are talking to {owner}." if is_owner else f"You are talking to {who}, not to {owner}; calling them “{owner}” or talking to them as if they were {owner} is the wrong person "
                                               f"(merely mentioning {owner} does not count).")
    return PROMPT.format(me=me, who=who, now=now, material=material[-2500:] or "(nothing)", chat=chat or "(nothing)",
                         sent=sent[:900], who_note=note)


_WORDS = re.compile(r"\d+|[a-z][a-z'-]{3,}")


def parse(raw: str, sent: str, chat: str) -> dict | None:
    """Return {kind, quote, against, correct} only when a recall is warranted; ignore results missing an exact quote or correction."""
    try:
        d = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("wrong") is not True:
        return None
    squeeze = lambda s: re.sub(r"[\W_]+", "", s).lower()  # noqa: E731
    q, a, c = (str(d.get(k) or "").strip() for k in ("quote", "against", "correct"))
    kind = str(d.get("kind") or "").strip().lower()
    if not squeeze(q) or squeeze(q) not in squeeze(sent) or not c or squeeze(c) == squeeze(sent):
        return None
    if kind == "fact":  # It must point at something really said: a number or at least two longer words have to appear in the chat
        said = set(_WORDS.findall(chat.lower()))
        hits = {w for w in _WORDS.findall(a.lower()) if w in said}
        if len(hits) < 2 and not any(w.isdigit() for w in hits):
            return None
    elif kind not in ("wrong person", "common knowledge"):
        return None
    return {"kind": kind, "quote": q, "against": a, "correct": c}
