"""Keeping the story straight without model calls: being challenged, being asked "did you really check", and
noticing that the character said it was somewhere too long ago to still be there."""
from __future__ import annotations

import re

CHALLENGE = re.compile(r"(?i)\bare you sure\b|\byou sure\b|\breally\?|\bfor real\?|\bthat'?s not (?:right|true)\b|\bi don'?t think so\b"
                       r"|\byou(?:'re| are)? (?:got it |remember(?:ing)? (?:it )?)?wrong\b|\bmaking (?:that|this|it|things|stuff) up\b|\bm(?:ade|ake) (?:that|this|it) up\b"
                       r"|\b(?:bs|bullshit|liar|lying)\b|\bhow (?:do|would|did) you know\b|\bsays who\b|\bwhere did you (?:hear|get) that\b")
CHALLENGE_NOTE = ("[They doubt what you just said] First check whether you had any basis for it (only [Current situation] or something "
                  "they said earlier counts). If you had none, admit it in your own words (you are not sure, you may be "
                  "mixing things up, it was a guess) and vary the wording. Do not dig in, add detail or invent a source. "
                  "If you did have a basis, say briefly what it was.")


# "Did you actually check?": look it up again no matter what happened before
VERIFY = re.compile(r"(?i)\bdid you (?:\w+ )?(?:check|look|search|google)|\bhave you (?:\w+ )?(?:checked|looked|searched)"
                    r"|\byou (?:didn'?t|never) (?:\w+ )?(?:check|look|search|google)|\b(?:check|look|search|google) (?:it |that )?(?:up )?again\b|\blook again\b")


_PLACE = (r"thrift store|library|farmers market|market|grocery store|supermarket|river|trail|park|diner|restaurant|mall|"
          r"bookstore|cafe|coffee shop|barbershop|pharmacy|shop|store|gym")
_ARRIVE = re.compile(rf"(?i)\b(?:at|in|by|got to|reached|still at|here at)\s+(?:the|a|this|that|my)\s+(?:\w+\s+)??({_PLACE})\b")
_LEAVE = re.compile(r"(?i)\b(?:heading (?:home|back|out)|on my way (?:home|back)|going home|went home|got home|home now|back home|i'?m home|"
                    r"left(?: the| already| there)?|leaving|just got back|i'?m back)\b")
STAY_LIMIT_MIN = 60  # longer than this away from home, "still there" stops making sense


def whereabouts(own: list, now) -> str:
    """From the character's own messages: the last place it said it was at, and since when.
    Returns one reminder line if that was over an hour ago and it never said it left, else "".
    own: StoredMessage, oldest first. now: datetime with a time zone."""
    place, since = "", None
    for m in own:
        hit = None
        for hit in _ARRIVE.finditer(m.text):
            pass
        leave = _LEAVE.search(m.text)
        if hit and not (leave and leave.start() > hit.start()):
            if hit.group(1).lower() != place:
                place, since = hit.group(1).lower(), m.created_at
        elif leave:
            place, since = "", None
    if not place or since is None:
        return ""
    minutes = int((now - since).total_seconds() // 60)
    if minutes < STAY_LIMIT_MIN:
        return ""
    return (f"[Where you said you were] At {since.astimezone(now.tzinfo):%H:%M} you said you were at the {place}. That was "
            f"{minutes // 60} h {minutes % 60} min ago, too long to still be there. You have left by now (home, or on the way), "
            f"so do not say you are still at the {place}.")
