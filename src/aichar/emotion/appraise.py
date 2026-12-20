"""Event appraisal: determine what an incoming message means to the character (praise, criticism, etc.).

Pipeline:
  Tier 1 (lexicon): filters whether a message warrants closer inspection; most messages stop here at zero cost.
  Tier 2 (rules): short, unambiguous lexicon hits are scored directly by rules.
  Tier 3 (model): invoked for negation, sarcasm, contrast, longer messages, or negative remarks from close peers
                  (rules cannot distinguish constructive feedback from personal rejection; falls back to rules if unavailable).

Event causes are stored as brief summaries (from the model or a type-based template) rather than raw text slices."""
from __future__ import annotations

import json
import re

from .engine import Appraisal, Event

LEX = {
    "praise":    (re.compile(r"(?i)\b(?:awesome|amazing|well done|good job|great job|nice work|reliable|cute|smart|clever|brilliant|proud of you|you'?re the best|thank(?:s| you)|couldn'?t have done it without)\b"), +0.6),
    "criticism": (re.compile(r"(?i)\b(?:such a mess|useless|stupid|idiot|dumb|so annoying|shut up|stop bugging me|disappoint\w*|you suck|terrible|not again)\b"), -0.6),
    "apology":   (re.compile(r"(?i)\b(?:i'?m sorry|sorry about|apologi[sz]e|my bad|was too harsh|shouldn'?t have)\b"), +0.5),
}
AMBIGUOUS = re.compile(r"(?i)\b(?:not|isn'?t|wasn'?t|never|yeah right|as if|lol|haha\w*|but|though|however)\b|\?")  # Negation, sarcasm, or contrast markers: defer to the model
# Reported speech: defer to the model to identify the actual speaker
RELAY = re.compile(r"(?i)\b(?:someone|people|everyone|he|she|they|somebody) (?:said|says|told|thinks?|called|calls)\b|\bi heard\b|\bapparently\b|\btold me (?:that )?you\b|\basked me to tell you\b|\bsaid you(?:'re| are)?\b|\b\w{2,20} says you\b")
HELP = re.compile(r"(?i)\bhelp\b|\burgent\b|\bemergency\b|\bwhat (?:do|should) i do\b|\bplease\b")
ASK_MOOD = re.compile(r"(?i)\bwhat'?s wrong\b|\bare you (?:ok|okay|alright|upset|mad|angry|sad)\b|\bhow (?:are|do) you feel\w*\b|\byour mood\b")
CLOSE_ENOUGH = 0.45  # Matches the engine threshold for close-peer hurt -> disappointment

APPRAISE_PROMPT = """You appraise events. Read a message someone sent to "$ME", decide what it means to $ME, and output only one JSON object.
Fields:
type: praise/criticism/thanks/apology/tease/insult/request/share/other
desirability: -1 to 1. Factual advice is about -0.3; blame aimed at $ME as a person is -0.7 or lower; jokes between friends are close to 0.
  Positive: they share good news (good grades, got something they wanted, had fun), care about $ME, miss $ME, or praise something $ME made.
  Negative: they tell of bad luck or sadness ($ME feels with them), are cold or dismissive, find $ME annoying, or say $ME forgot or got something wrong.
  Everyday talk, questions and saying what they are doing are close to 0, with low importance.
importance: 0 to 1
unexpected: 0 to 1
boundary: is it offensive or pushy, true/false
topics: at most 3 topic words
confidence: 0 to 1, how sure you are. Give low values for irony, jokes or too little information
relayed: is the criticism or nasty remark something the speaker passes on from someone else ("someone says you...", "he said you...", "NeMo says you..."), true/false.
  Then the speaker is only the messenger: set desirability by the remark itself, but write the summary as "heard that someone says...", not "insulted by {name}"
summary: at most 8 words, what happened from $ME's point of view, calling the speaker "{name}", for example "{name} said the notes are messy"
---
The speaker's relation to $ME: {who}
Chat before this message (context only, judge just the last message):
{context}
Message: {text}"""

# Fallback cause templates by event type when no model summary is available
CAUSE_TEMPLATES = {
    "praise": "{name} gave praise",
    "thanks": "{name} said thanks",
    "criticism": "{name} criticised something",
    "insult": "{name} was insulting",
    "apology": "{name} apologised",
    "tease": "{name} was teasing",
    "request": "{name} needs something",
    "share": "{name} shared something",
}


def cause_for(kind: str, name: str) -> str:
    return CAUSE_TEMPLATES.get(kind, "something {name} said").format(name=name or "they")


def lexicon_hits(text: str) -> list[tuple[str, float]]:
    return [(k, v) for k, (rx, v) in LEX.items() if rx.search(text)]


def is_clear(text: str, hits: list[tuple[str, float]]) -> bool:
    """Return whether a lexicon hit is clear enough to be scored directly by rules."""
    return len(hits) == 1 and not AMBIGUOUS.search(text) and not RELAY.search(text) and len(text) <= 90


def needs_model(text: str, hits: list[tuple[str, float]], closeness: float = 0.0) -> bool:
    """Return whether a lexicon hit should be routed to the model for appraisal."""
    if not is_clear(text, hits):
        return True
    return hits[0][1] < 0 and closeness >= CLOSE_ENOUGH  # Negative remarks from close peers warrant more accurate model appraisal


def rule_event(text: str, hits: list[tuple[str, float]], actor: str, name: str = "") -> Event:
    kind, value = hits[0]
    return Event(kind, Appraisal(value, 0.5, "other"), actor, "lexicon", 0.6, cause_for(kind, name))


def parse_model_appraisal(raw: str, actor: str, name: str = "") -> Event | None:
    """Parse model output; returns None on failure (better no reaction than a wrong one)."""
    try:
        j = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        kind = str(j["type"])
        summary = str(j.get("summary") or "").strip()[:80] or cause_for(kind, name)
        if j.get("relayed") is True and float(j["desirability"]) < 0:
            # Reported harsh remarks still sting, but don't blame the messenger (no grudge or affinity drop)
            actor = ""
            if name and name in summary:
                summary = "heard that someone says bad things"
        return Event(
            kind,
            Appraisal(
                float(j["desirability"]),
                float(j["importance"]),
                "other",
                float(j.get("unexpected", 0.3)),
                boundary=bool(j.get("boundary")),
                topics=tuple(str(t) for t in j.get("topics", []))[:3],
            ),
            actor,
            "llm",
            max(0.0, min(0.9, float(j.get("confidence", 0.5)))),
            summary,
        )
    except Exception:
        return None
