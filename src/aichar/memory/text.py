"""Text similarity for finding memories. Plain Python: no model calls and no full-text index.

Texts are compared by their content words. Function words (the, of, you, will...) carry no meaning here and are dropped,
and common endings are cut off so that "walks", "walked" and "walking" count as the same word.
There are only hundreds to a few thousand memories, so comparing them one by one is fast enough on any database.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_STOP = frozenset(
    "a an the and or but so if then than that this these those there here it its i me my mine we us our you your yours he him his she "
    "her hers they them their who whom whose which what when where why how is am are was were be been being do does did done doing "
    "have has had having will would shall should can could may might must not no nor to of in on at by for from with without about "
    "into onto over under up down out off as just also too very really quite still even only again more most much many some any all "
    "each other another such own same s t d ll m re ve don didn doesn isn aren wasn weren won wouldn couldn shouldn hasn haven hadn "
    "ok okay yes yeah yep hey hi oh um well like get got go going went gone come came say said says tell told ask asked thing things "
    "because while until since after before during now today let lets maybe one".split())


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    for end, least in (("ing", 6), ("ed", 5)):
        if w.endswith(end) and len(w) >= least:
            w = w[:-len(end)]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":  # running -> run
                w = w[:-1]
            break
    else:
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-2] if w.endswith(("ches", "shes", "sses", "xes")) else w[:-1]
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def grams(text: str) -> frozenset[str]:
    """The content words of a text, with common endings removed."""
    out: set[str] = set()
    for tok in _WORD.findall(text.lower().replace("\u2019", "'")):
        tok = re.sub(r"'(?:s|re|ve|ll|d|m|t)$", "", tok)
        if len(tok) >= 2 and tok not in _STOP:
            out.add(_stem(tok))
    return frozenset(out)


def relevance(query: frozenset[str], memory: frozenset[str]) -> float:
    """How relevant a memory is to the current topic, 0..1: one shared word is about 0.33, three or more are 1."""
    return min(1.0, len(query & memory) / 3)


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """How alike two memories are, 0..1 (used to tell whether they are about the same thing)."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
