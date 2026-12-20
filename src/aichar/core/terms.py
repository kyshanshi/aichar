"""Placeholders for the character's name and forms of address.

Prompts avoid hardcoding names and use placeholders configured from the persona file at startup,
which the route substitutes before calling the model:
- $ME     character's name (persona.name)
- $OWNER  what the character calls the owner (persona.owner_title)
- $WHO    one-line character identity (persona.identity)"""
from __future__ import annotations

import re

_terms = {"$OWNER": "the owner", "$ME": "the character", "$WHO": "an ordinary person"}


def set_terms(*, me: str = "", owner: str = "", who: str = "") -> None:
    """Configure once at startup; empty values fall back to defaults."""
    _terms.update({"$OWNER": owner or "the owner", "$ME": me or "the character", "$WHO": who.rstrip(".") or "an ordinary person"})


def fill(text: str) -> str:
    if "$" in text:
        for key, value in _terms.items():
            text = text.replace(key, value)
    return text


class rx:
    """Placeholder-aware regex: compiled lazily with current terms and recompiled automatically if terms change."""

    def __init__(self, pattern: str, flags: int = 0) -> None:
        self._pattern, self._flags = pattern, flags
        self._cache: tuple[tuple, re.Pattern] | None = None

    def _re(self) -> re.Pattern:
        key = tuple(_terms.values())
        if self._cache is None or self._cache[0] != key:
            p = self._pattern
            for k, v in _terms.items():
                p = p.replace(k, re.escape(v))
            self._cache = (key, re.compile(p, self._flags))
        return self._cache[1]

    def __getattr__(self, name: str):  # search / match / sub / findall ...
        return getattr(self._re(), name)


def mentions(name: str, text: str) -> bool:
    """Does the text contain this name as a whole word? ("Sam" is not in "same".)"""
    return len(name) >= 2 and bool(re.search(rf"(?i)(?<!\w){re.escape(name)}(?!\w)", text or ""))
