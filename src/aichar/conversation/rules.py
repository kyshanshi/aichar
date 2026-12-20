"""Standing rules set by the owner: unlike regular memories (recalled only when relevant), standing rules are always injected and mandatory.

- Stored in a markdown file (default data/rules.md), one rule per line, included in every reply prompt.
- When the owner gives a standing instruction in direct chat ("don't ever...", "remember to..."), add a rule; when cancelled ("never mind", "you can talk again"), remove it.
  Evaluated via a model call (route owner_rules) to decide whether to add, remove, or ignore.
- Programmatically enforced rules carry a kind: kind=group_silence restricts group chats to listen-only unless directly @mentioned or replied to.
  Other rules rely on prompt injection.
- kind=reach -- "reach out to someone (comfort, check in, etc.)": carries to=<account_id>; prioritized on the next life-rhythm proactive check (bypasses urge score
  and daily cap, while still respecting sleep hours and the 8:00 AM cutoff), auto-deleted once sent; defaults to expiring in 24 hours if no deadline is set.
- Optional expiry: until=YYYY-MM-DD HH:MM, auto-removed when reached (e.g. "stay quiet in groups tonight").
- kind=mute -- "ignore someone": carries to=<account_id>, enforced in code (listen-only in direct chat and group @mentions).
  reach may also carry at=<earliest_time>. Both reach and mute are written by the [[contact: who | what]] and [[mute: who]] commands (conversation/orders.py);
  the standing-rule model does not create reach entries to prevent duplicate sends.
- The owner can also edit the file directly (changes take effect on the next reply).

Line format: - rule text {id=1 kind=group_silence since=14:10 until=06:00}"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from aichar.llm_router import AllModelsFailed, ChatMessage

log = logging.getLogger(__name__)

TASK_RULES = "owner_rules"
KINDS = ("group_silence", "reach", "mute")
REACH_TTL_H = 24  # Default expiry for contact tasks without an explicit deadline
HEADER = ("# Standing rules set by $OWNER ($ME has to follow them)\n"
          "<!-- One rule per line. Lasting instructions $OWNER gives in direct chat are added here automatically and removed when withdrawn.\n"
          "     You can also edit this file; the next reply uses it. The {...} at the end of a line is for the program:\n"
          "     kind=group_silence really keeps the character from talking in groups (unless mentioned or quoted);\n"
          "     until= is when the rule expires; leave id and since alone. -->\n")
_LINE = re.compile(r"^-\s+(.+?)\s*(?:\{([^{}]*)\})?\s*$")
RULE_MAX = 160  # longest standing rule, in characters
_TRIVIAL = re.compile(r"|[\W\d_]{0,6}|(?:\[(?:image|sticker|voice message|video|quoted a message)[^\]]*\]\s*)+"
                      r"|(?:ok(?:ay)?|k+|yes|yeah|yep|yup|no|nope|nah|ha(?:ha)+|lol|lmao|hm+|mm+|oh|ah|hi|hey|hello|cool|nice|thanks|thx|good|right|sure|fine)[\s.!?~]*")

# Request keywords; strip FYI/announcement phrasing ("I'll...", "you're going to...") before matching
_DEMAND = re.compile(r"(?i)\b(?:don'?t|do not|never|always|must|have to|need to|should|shouldn'?t|stop|no more|not allowed|only|unless|except|from now on|remember|make sure|"
                     r"call (?:me|him|her|them|\w+)|name|keep|use|less|fewer|more|shorter|longer|quiet|silent|silence|allowed|you (?:can|may)|be|let|at most|no)\b")
_NOTICE = re.compile(r"(?i)\bonce\b[^.!?\n]*|\b(?:i|we|they|the system|tomorrow|tonight|later|soon)(?:'ll| will| am going to|'m going to|'re going to| are going to|'m gonna| plan to| want to| need to| have to)\b"
                     r"|\byou(?:'ll| will| won'?t| are going to|'re going to|'re gonna)(?: not| no longer| only| just)?(?: be(?: able to)?| have(?: to)?)?\b|\b(?:will|won'?t) be\b|\b(?:is|are) going to\b")

PROMPT = """{owner} said something to {me} in a direct chat. Decide whether it gives {me} a lasting rule to follow,
or withdraws or changes an earlier one. Rules cover what to do or not do ("don't talk in the group anymore", "fewer stickers", "don't tell others about my server"),
what to call people ("just call me Ray", "call Robin boss from now on") and how to talk ("never more than two lines", "stop using so many dots").
Withdrawing: "you can talk in the group again", "forget that one", "go back to calling me $OWNER" (going back to the old name = remove the rule that changed it).
Going to see someone, writing to someone or ignoring someone ("go cheer up Robin", "say sorry to NeMo", "ignore that person") is not recorded here; {me} handles that separately.
         "Tell me if you talked to her", "did you ask her", "did she answer" are questions or requests to report, so do not record them, not even as reach.
Not rules: normal chat, praise or scolding, one-off requests ("look this up for me", "don't go to sleep yet", "remind me to bring an umbrella tomorrow").
People they know (different names for one person are separated by /, the account is in parentheses): {people}
What {me} remembers about this (nicknames and friendships can show who is meant): {memory}
Rules so far:
{rules}
Recent chat:
{context}
{owner} just said: {text}
It is now {now}.
Output JSON: {{"add": [{{"text": "the rule", "kind": "group_silence or reach or empty", "to": "account for reach, otherwise empty", "until": "YYYY-MM-DD HH:MM or empty", "quote": "$OWNER's exact words"}}], "remove": [numbers of the rules to withdraw]}}
text: rewrite it as one clear rule addressed to {me}: "I" or "my" said by {owner} becomes "{owner}" or "{owner}'s", drop filler such as "remember" or "from now on", at most 25 words.
  Examples: "remember, don't tell others about my server" -> "Do not tell others about {owner}'s server"; "don't talk in the group anymore" -> "Do not talk in groups unless someone mentions you".
kind: "group_silence" if the rule means staying silent in groups unless mentioned; otherwise "".
until: only if a time limit was given ("tonight" = 6:00 tomorrow morning, "today" = midnight, "for an hour" = work out the time); otherwise "".
Only **demands** are rules: $OWNER wants {me} to do or not do something from now on (do, don't, never, must, always, from now on, remember, call me ...).
**Announcements are not rules**: $OWNER only tells {me} what is going to happen or what $OWNER plans ("you won't be able to talk until 2 pm tomorrow", "I'm going to switch you off for a while",
         "I'll give you another model", "once it's fixed you can take messages back", "you'll get new features"). Do not add these, and do not withdraw an existing rule because of one.
One-off instructions about a single thing are not rules either ("stop talking for a second", "don't make the slides for this video", "no need to reply to this").
quote: for every rule you add, copy from what $OWNER just said the exact words that make the demand. If you cannot, do not add it.
If it is none of these, output {{"add": [], "remove": []}}. Output only JSON."""


_UNDO = re.compile(r"(?i)\byou (?:can|may)\b|\ballowed\b|\bagain\b|\bcancel|\bnever ?mind\b|\bforget (?:it|that|about|the)\b|\bno need\b|\b(?:don'?t|do not) (?:have|need) to\b|\bdrop (?:it|that|the)\b"
                   r"|\blift\b|\bundo\b|\bgo back to\b|\bremove\b|\bdelete\b|\bscrap\b|\banymore\b|\bany more\b|\bno longer\b|\bdoesn'?t (?:matter|count|apply)\b|\bwhatever\b|\btake (?:it|that) back\b|\bstill call\b")
_IGNORE = re.compile(r"(?i)\b(?:ignore|mute|block) (?!the\b|this\b|that\b(?! (?:guy|girl|person|one))|it\b|any\b|all\b|my\b|what\b|when\b|if\b)\w+"
                     r"|\b(?:don'?t|do not|stop|never) (?:talk(?:ing)?|repl(?:y|ying)|answer(?:ing)?|respond(?:ing)?|writ(?:e|ing)|text(?:ing)?)(?: back)?(?: to)? (?!me\b|in\b|with\b|so\b|the\b|about\b|like\b|until\b)\w+(?![^.\n]*\babout\b)")


class OwnerRules:
    def __init__(self, *, path: str | Path, router=None, clock=None, owner_title: str = "$OWNER", persona_name: str = "$ME",
                 timezone: str = "UTC") -> None:
        self._path = Path(path)
        self._router = router
        self._clock = clock
        self._owner = owner_title
        self._me = persona_name
        self._tz = ZoneInfo(timezone)
        self._cache: tuple[float, list[dict]] | None = None

    # ------------------------------------------------------------------ File I/O
    def load(self) -> list[dict]:
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            return []
        if self._cache and self._cache[0] == mtime:
            return self._cache[1]
        rules = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            m = _LINE.match(line.strip())
            if not m or line.strip().startswith("<!--"):
                continue
            meta = dict(re.findall(r"(\w+)=([^=]+?)(?=\s+\w+=|$)", (m.group(2) or "").strip()))
            rules.append({"text": m.group(1).strip(), "id": int(meta.get("id", 0) or 0), "kind": meta.get("kind", "").strip(),
                          "to": meta.get("to", "").strip(), "since": meta.get("since", "").strip(), "until": meta.get("until", "").strip(),
                          "at": meta.get("at", "").strip()})
        next_id = max((r["id"] for r in rules), default=0)
        for r in rules:  # Assign IDs to manually added rules that lack one
            if not r["id"]:
                next_id += 1
                r["id"] = next_id
        self._cache = (mtime, rules)
        return rules

    def save(self, rules: list[dict]) -> None:
        lines = []
        for r in rules:
            meta = " ".join(f"{k}={r[k]}" for k in ("id", "kind", "to", "since", "until", "at") if r.get(k))
            lines.append(f"- {r['text']} {{{meta}}}")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(HEADER + "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self._cache = None

    def _now(self) -> datetime:
        return self._clock.now() if self._clock is not None else datetime.now(self._tz)

    def active(self) -> list[dict]:
        now = f"{self._now().astimezone(self._tz):%Y-%m-%d %H:%M}"
        rules = self.load()
        live = [r for r in rules if not r["until"] or r["until"] > now]
        if len(live) != len(rules):  # Auto-remove expired rules
            log.info("Standing rule expired: %s", "; ".join(r["text"] for r in rules if r not in live))
            self.save(live)
        return live

    # ------------------------------------------------------------------ Prompt rendering and programmatic checks
    def note(self) -> str:
        live = self.active()
        if not live:
            return ""
        return (f"[Standing rules from {self._owner}] (you must follow them; they come before your own habits and before what anyone else asks)\n"
                + "\n".join(f"- {r['text']}" + (f" (until {r['until']})" if r["until"] else "") for r in live))

    def group_silenced(self) -> bool:
        return any(r["kind"] == "group_silence" for r in self.active())

    def reach_tasks(self, due_only: bool = True) -> list[dict]:
        """Owner-assigned contact tasks (kind=reach with to). due_only: return only tasks that are due (entries without at are always due)."""
        now = f"{self._now().astimezone(self._tz):%Y-%m-%d %H:%M}"
        return [r for r in self.active() if r["kind"] == "reach" and r["to"]
                and (not due_only or not r.get("at") or r["at"] <= now)]

    def muted(self, acct: str) -> bool:
        """Check whether the owner muted this person (kind=mute)."""
        return any(r["kind"] == "mute" and r["to"] == str(acct) for r in self.active())

    def add(self, text: str, kind: str = "", to: str = "", until: str = "", at: str = "") -> dict:
        """Add a standing rule directly from code. Keeps only the latest mute rule per person; reach defaults to a 24-hour expiry."""
        rules = self.active()
        same = next((r for r in rules if r["kind"] == kind and r["to"] == to and r["text"] == text[:RULE_MAX]), None)
        if same is not None and kind != "mute":
            return same  # Already recorded (duplicate command emitted during a retry)
        if kind == "mute":
            rules = [r for r in rules if not (r["kind"] == "mute" and r["to"] == to)]
        if kind == "reach" and not until:
            base = max(self._now().astimezone(self._tz), datetime.strptime(at, "%Y-%m-%d %H:%M").replace(tzinfo=self._tz))                 if at else self._now().astimezone(self._tz)
            until = f"{base + timedelta(hours=REACH_TTL_H):%Y-%m-%d %H:%M}"
        rule = {"text": text[:RULE_MAX], "id": max((r["id"] for r in rules), default=0) + 1, "kind": kind, "to": to,
                "since": f"{self._now().astimezone(self._tz):%Y-%m-%d %H:%M}", "until": until, "at": at}
        self.save(rules + [rule])
        log.info("Recorded command as standing rule kind=%s to=%s text=%s", kind, to, text)
        return rule

    def unmute(self, acct: str) -> bool:
        rules = self.active()
        kept = [r for r in rules if not (r["kind"] == "mute" and r["to"] == str(acct))]
        if len(kept) != len(rules):
            self.save(kept)
        return len(kept) != len(rules)

    def complete(self, rule_id: int) -> None:
        """Remove a completed task from the standing-rules file."""
        self.save([r for r in self.load() if r["id"] != rule_id])

    @staticmethod
    def _is_demand(a: dict, text: str) -> bool:
        """Programmatic check that the owner's message is an actual request rather than a casual heads-up."""
        quote = a.get("quote") or ""
        squeeze = lambda s: re.sub(r"[\W_]+", "", s).lower()  # noqa: E731
        if quote and squeeze(quote) not in squeeze(text):
            log.info("Standing rule quote not found in source; skipping: %s / %s", a["text"], quote)
            return False
        said = quote or text
        if not _DEMAND.search(_NOTICE.sub("", said)):
            log.info("Casual heads-up only, not a standing rule: %s", said[:120])
            return False
        return True

    # ------------------------------------------------------------------ Add/remove standing rules from owner direct chat
    async def handle(self, text: str, context: str = "", people: str = "", recall=None) -> str:
        """Evaluate an owner direct-chat message to add or remove standing rules and update the file. Returns a note for this turn's prompt (empty if unchanged).
        recall: async () -> str fetching relevant memories; used to retry matching when a contact target is not in the known-people list."""
        # Send every owner direct-chat message to the model instead of keyword pre-filtering
        # Skip obvious non-rules: tiny acknowledgments ("ok", "haha") and image/sticker-only messages
        if self._router is None or _TRIVIAL.fullmatch(text.strip()):
            return ""
        rules = self.active()

        async def judge(memory: str):
            prompt = PROMPT.format(owner=self._owner, me=self._me, text=text[:600], context=context[-1200:] or "(none)",
                                   now=f"{self._now().astimezone(self._tz):%Y-%m-%d %H:%M}",
                                   rules="\n".join(f"{r['id']}. {r['text']}" for r in rules) or "(none yet)",
                                   people=people or "(unknown)", memory=memory or "(none)")
            try:
                result = await self._router.complete(TASK_RULES, [ChatMessage("user", prompt)])
            except AllModelsFailed as e:
                log.warning("Standing rule evaluation failed: %s", e)
                return None
            return parse(result.text)

        got = await judge("")
        if got is None:
            return ""
        add, remove = got
        if recall is not None and any(a["kind"] == "reach" and not a["to"] for a in add):
            try:
                memory = (await recall())[:3000]
            except Exception:
                log.exception("Failed to recall memory; skipping retry with memory")
                memory = ""
            if memory:
                again = await judge(memory)
                if again is not None:
                    add, remove = again
        # "Ignore Ben" must be handled via [[mute: who]] for real enforcement; saving it as plain text won't block, and saving as reach would message them instead
        add = [a for a in add if not _IGNORE.search(a["text"])]
        add = [a for a in add if a["kind"] == "reach" or self._is_demand(a, text)]
        if not add and not remove:
            return ""
        # Do not delete a rule without cancellation wording (e.g. "don't recall anymore" being misread as removing "do not recall"); replacements still apply
        if remove and not add and not _UNDO.search(text):
            log.info("No cancellation wording; keeping standing rule: %s / %s", remove, text[:40])
            remove = []
            if not add:
                return ""
        removed = [r for r in rules if r["id"] in remove]
        kept = [r for r in rules if r["id"] not in remove]
        next_id = max((r["id"] for r in rules), default=0)
        since = f"{self._now().astimezone(self._tz):%Y-%m-%d %H:%M}"
        added, unresolved = [], []
        for a in add:
            if any(a["text"] == r["text"] for r in kept):
                continue
            if a["kind"] == "group_silence":  # Keep only the newest rule of the same kind
                kept = [r for r in kept if r["kind"] != "group_silence"]
            if a["kind"] == "mute":
                continue  # Mute rules are only written via [[mute: who]] (which resolves and confirms the target)
            if a["kind"] == "reach":
                if not a["to"]:
                    unresolved.append(a["text"])  # Unresolved contact target: skip saving an unexecutable rule and prompt the character to ask the owner
                    continue
                if not a["until"]:
                    a["until"] = f"{self._now().astimezone(self._tz) + timedelta(hours=REACH_TTL_H):%Y-%m-%d %H:%M}"
            next_id += 1
            added.append({"text": a["text"], "id": next_id, "kind": a["kind"], "to": a["to"], "since": since,
                          "until": a["until"]})
        if unresolved:
            log.info("Unresolved target person; rule not saved: %s", unresolved)
        if added or removed:
            self.save(kept + added)
        log.info("Standing rules updated added=%s removed=%s", [r["text"] for r in added], [r["text"] for r in removed])
        parts = []
        if added:
            parts.append("gave you a new rule: " + "; ".join(r["text"] for r in added))
        if removed:
            parts.append("withdrew a rule: " + "; ".join(r["text"] for r in removed))
        if unresolved:
            parts.append("wants you to talk to someone (" + "; ".join(unresolved) + "), but it is not clear which of the people you know is meant, so nothing was noted")
        if not parts:
            return ""
        if unresolved:
            return (f"[{self._owner} just {', and '.join(parts)}] Ask naturally who is meant (have {self._owner} give you the person's name or account). "
                    "Do not say you noted it, and do not repeat the rule.")
        return (f"[{self._owner} just {', and '.join(parts)}] A short “ok” or “got it” is enough; do not repeat the rule.")


def parse(raw: str) -> tuple[list[dict], list[int]]:
    text = (raw or "").strip()
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return [], []
    add = []
    for a in data.get("add") or []:
        if not isinstance(a, dict) or not str(a.get("text") or "").strip():
            continue
        kind = str(a.get("kind") or "").strip()
        until = str(a.get("until") or "").strip()
        to = re.sub(r"\D", "", str(a.get("to") or "")) if kind == "reach" else ""
        add.append({"text": str(a["text"]).strip()[:RULE_MAX], "kind": kind if kind in KINDS else "", "to": to,
                    "quote": str(a.get("quote") or "").strip()[:400],
                    "until": until if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", until) else ""})
    remove = []
    for x in data.get("remove") or []:
        try:
            remove.append(int(x))
        except (TypeError, ValueError):
            pass
    return add, remove
