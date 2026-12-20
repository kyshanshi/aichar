"""Health and food limits: allergies, things someone cannot eat, chronic conditions, fears, injuries and illness.

They need their own path: they matter even when the wording of the current topic is different ("is this cookie ok for me?"
does not look like "allergic to peanuts") and however old they are. Ordinary recall handles neither. So code recognises them
by wording, includes them whenever the character talks to that person, and never lets them fade; passing ones (a cold, a
sprained ankle) are dropped after a while. No extra model calls and no database changes.
"""
from __future__ import annotations

import re

from .text import grams

_TAKE = r"(?:eat|drink|have|touch|smell|handle|stand)"
# Lasting: always valid
_LASTING = re.compile(
    r"(?i)\ballerg(?:y|ies|ic)\b|\bintoleran(?:t|ce)\b|\bceliac\b|\bgluten[- ]free\b|\b(?:vegetarian|vegan)\b|"
    rf"\b(?:can'?t|cannot|can not|not allowed to|must not|mustn'?t) {_TAKE}\b|\bquit (?:drinking|smoking|alcohol|coffee|sugar)\b|"
    r"\b(?:never|doesn'?t|don'?t|does not|do not) (?:eats?|drinks?) (?!lunch|breakfast|dinner|much|enough|anything|well|yet|before|after|at\b|in\b|on\b|out\b|it\b)[a-z]+|"
    r"\b(?:heart|liver|kidney|thyroid|joint|back|neck|stomach|knee) (?:disease|condition|problems?|trouble|issues?)\b|\bbad (?:back|knees?|heart|stomach)\b|"
    r"\basthma|\bepilep|\bdiabet|\bhigh blood pressure\b|\blow blood sugar\b|\banemi|\bmigraines?\b|\bdepression\b|\banxiety disorder\b|\bbipolar\b|\bchronic\b|"
    r"\bclaustrophob|\b(?:car|sea|motion|air)[- ]?sick(?:ness)?\b|\bcolou?r[- ]?blind|\bpregnant\b|\bfaints? at\b|"
    r"\b(?:afraid|scared|terrified|fear) of (?:the dark|heights|deep water|water|dogs?|cats?|snakes?|bugs|insects|cockroach(?:es)?|spiders?|mice|rats|birds|ghosts|thunder|blood|needles|flying|crowds)\b")
# Passing: over after a while
_PASSING = re.compile(
    r"(?i)\b(?:has|have|had|having|got|caught|getting|with) (?:a |the )?(?:bad )?(?:cold|flu|fever|cough|stomach ?ache|toothache|headache)\b|\bfever\b|\bthe flu\b|\b(?:is|are|am|was|feels?|feeling|i'?m|got) (?:really )?(?:sick|ill)\b|"
    r"\bsprain|\btwisted (?:my|his|her|their|an?) |\bfractur|\bbroke (?:my|his|her|their|an?) (?:arm|leg|ankle|wrist|foot|toe|finger|rib|nose|hand)\b|\bsurgery\b|\bin (?:the )?hospital\b|"
    r"\binjur|\bhurt (?:my|his|her|their) |\bwisdom tooth|\bdiarrhea|\bheat ?stroke|\bfood poisoning\b|\binflam|\b(?:period|stomach) cramps\b")
PASSING_DAYS = 10
# Recovered or no longer true: not carried along, and the earlier one is dropped too
_OVER = re.compile(
    r"(?i)\b(?:no longer|not|isn'?t|aren'?t|wasn'?t) (?:\w+ )?(?:allergic|afraid|scared|sick|ill|vegetarian|vegan|pregnant)\b|\bcan (?:eat|drink|have) [^.,]{1,30}(?:now|again)\b|"
    r"\brecovered\b|\bhealed\b|\bcured\b|\b(?:is|are|feels?|got|all|much) (?:all |much |fully )?better\b|\bis (?:fine|ok|okay) (?:now|again)\b|\bover (?:the|her|his|their|my) (?:cold|flu|fever)\b|\b(?:cold|fever|cough|flu) is gone\b")
_TOPIC = re.compile(r"(?i)\b(?:eat|drink|allerg|foot|leg|ankle|stomach|sick|ill|injur|afraid|scared|cold|fever|cough|flu|back|knee|arm|hand)")
_SOMEONE_ELSE = re.compile(
    r"(?i)\b(?:roommate|classmate|friend|coworker|colleague|mom|mum|mother|dad|father|grand\w+|aunt|uncle|cousin|sister|brother|partner|boyfriend|girlfriend|wife|husband|"
    r"boss|teacher|kid|son|daughter|child|baby|cat|dog)(?:'s)?\b[^.,]{0,24}\b(?:allerg\w+|can'?t|cannot|doesn'?t|never|stomach|asthma|has|had|got|is|was|broke|sick|fever|surgery|hospital|injur\w+)\b")
_JOKE = re.compile(
    r"(?i)\ballerg(?:y|ic) to (?:my |the )?(?:work(?:ing)?|school|class(?:es)?|study(?:ing)?|homework|exams?|mornings?|getting up|mondays?|people|humans|math|teachers?|boss|clients?|effort|the world|adulting)\b"
    r"|\bkidding\b|\bmay be a joke\b")


def kind_of(text: str, name: str = "") -> str:
    """Is this memory about health: "lasting", "passing", "over" (no longer true) or "" for none of these.
    name: the person it belongs to; "Robin's roommate is allergic" is not about Robin."""
    t = text or ""
    if _JOKE.search(t):
        return ""
    over = _OVER.search(t)
    hit = _LASTING.search(t) or _PASSING.search(t)
    if over and (hit or _TOPIC.search(t)):
        return "over"
    if not hit or _SOMEONE_ELSE.search(t):
        return ""
    return "lasting" if _LASTING.search(t) else "passing"


_FILLER = grams("$OWNER $ME allergic allergy cannot can't not no longer already used always since childhood year checked fine doctor better "
                "recovered healed anymore eat drink afraid scared has have is was now again")


def things(text: str) -> set[str]:
    """What it is about (which food, which body part), used to match "recovered" with the earlier entry."""
    return set(grams(re.sub(r"\(previously: .*?\)", "", text or "")) - _FILLER)


_PART = r"(foot|feet|ankle|leg|knee|hand|wrist|arm|shoulder|back|neck|throat|eyes?|ears?|tooth|teeth|stomach|head|cold|fever|cough|cut|wound)"
_RECOVER = re.compile(
    rf"(?i)\b(?:my|the) {_PART}(?: (?:is|are|feels?|got)|'s)? [^.?!,]{{0,16}}\b(?:better|fine|healed|gone|ok|okay|good again|doesn'?t hurt|stopped hurting)\b")


def recovering(text: str) -> str:
    """"My ankle is better": which part. "" if the text is nothing like that."""
    m = _RECOVER.search(text or "")
    return m.group(1).lower() if m else ""


_CORE = re.compile(
    r"(?i)\b(peanut|nut|seafood|shellfish|shrimp|crab|milk|lactose|dairy|egg|mango|peach|alcohol|coffee|spicy|ice|pollen|penicillin|dust|cat|dog|snake|spider|height|gluten|"
    r"foot|ankle|leg|knee|hand|wrist|arm|stomach|tooth|back|cold|fever|cough|flu)(?:s|es)?\b")


def same_thing(a: str, b: str) -> bool:
    x, y = {w.lower() for w in _CORE.findall(a)}, {w.lower() for w in _CORE.findall(b)}
    return bool(x & y) if x and y else bool(things(a) & things(b))


def pick(items: list, name: str, now, limit: int = 6) -> list:
    """Select active health/care notes for a person (all lasting ones, plus passing ones within PASSING_DAYS), newest first."""
    out, over = [], []
    for it in sorted(items, key=lambda x: (x.created_at, x.id), reverse=True):
        k = kind_of(it.text, name)
        if k == "over":
            over.append(it.text)
        elif k and not any(same_thing(it.text, o) for o in over):  # Skip earlier entries marked as recovered later
            if k == "passing" and (now - it.created_at).total_seconds() > PASSING_DAYS * 86400:
                continue
            if any(same_thing(it.text, p.text) and kind_of(p.text, name) == k for p in out):
                continue  # Keep only the latest entry per condition
            out.append(it)
    out.sort(key=lambda x: kind_of(x.text, name) != "lasting")
    return out[:limit]
