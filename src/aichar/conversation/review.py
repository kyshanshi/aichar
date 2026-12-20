"""Draft review: check the first draft against a list of rules before sending and fix only what breaks one.

Checking phrase by phrase with patterns misfires easily, and separate checks cannot see each other, so this is one step.

How it works (conversation.review: true):
- Format issues (lists, headings, bold, help-desk tone, bracketed actions, too long) are spotted by code
  (style.format_problems) and handed to the review instead of causing a rewrite of their own.
- Rules that need understanding live in config/reply_rules.md, one per line. You can edit them; the next reply uses them.
- One model call: it gets the rules, the recent chat, what the character said elsewhere in the last hours, the material of
  this turn and the draft, and only POINTS OUT which rule is broken, the exact words, and "delete" or "change to ...".
  (Small models often spot a problem and then return the reply unchanged or only half fixed.)
- If everything is "delete" and the words are found, code removes them without another call. If something needs different
  words, the chat model rewrites it once, in character and with the full prompt. On errors the first draft is sent.
- Hard floor: when someone asked the character something, the fix can never end in silence.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

TASK_REVIEW = "reply_review"
_rules_cache: dict[str, tuple[float, str]] = {}

PROMPT = """You are checking a message that the chat character "{me}" is about to send. Who {me} is: $WHO. {me} texts like a normal young person: short sentences, no full stop at the end, an emoji now and then.
Part of the character (this is correct, never a violation, and must never be changed): {me} is simply {me} and does not know about being an AI. If someone calls {me} an AI, a bot, a program or an agent, then being puzzled, denying it or asking back are all fine. Never turn that into admitting it.
It is now {now}.

## Rules
{rules}

## What {me} has to go on (notes given for this turn: things looked up, memories, the day's plan, the think-first notes; anything not here, {me} does not know)
{material}

## What {me} said in all chats over the last hours (time, words)
{said}

## Recent chat with {who} (time, speaker: words)
{chat}

## {who} just said
{incoming}

## Draft
{draft}
{fmt}
Check the draft against each rule. Be accurate: only clear violations count, and if in doubt it is not one. Mind what the rules say does not count.
If nothing is broken, output only {{"ok": true}}.
Otherwise output {{"ok": false, "problems": [{{"rule": number, "where": "the offending words, copied exactly from the draft, as short as possible, only that sentence or half sentence", "before": "(rules 1 to 6 only) the exact earlier line by {me} or {who}", "fix": "delete" or "change to ... (one sentence saying what it should mean)"}}]}}.
Rules 1 to 6 are only broken if it was said, asked or reminded before: "before" must be copied exactly, as short as possible, from what {me} said over the last hours or from the recent chat. If there is no such line, the rule is not broken; do not report it.
"fix" must never ask for facts that are not in what {me} has to go on (weather, prices, news, numbers). If it was not looked up, {me} does not know, and saying so or telling them to check is right.
Use "delete" whenever possible, as long as what remains still reads well and still answers {who}. Use "change to ..." only when deleting would leave a reply that misses the point or the words need to be different.
Before choosing "delete", read what would remain from the start. If it now opens cold, impatient or dismissive ("whatever then", "oh well", "up to you"), or if the deleted part was the only one responding to how {who} feels, use "change to ..." instead.
Do not write the corrected reply. Output only JSON."""


def load_rules(path: str) -> str:
    """Read the rule list, cached by modification time, so edits apply to the next reply. Returns "" if unreadable."""
    p = Path(path)
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return ""
    hit = _rules_cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith(">")]
    text = "\n".join(lines)
    _rules_cache[path] = (mtime, text)
    return text


def build_prompt(*, me: str, who: str, now: str, rules: str, material: str, said: str, chat: str, incoming: str,
                 draft: str, fmt: list[str]) -> str:
    fmt_note = ("\n## Format issues found by code (fix these too)\n" + "\n".join(f"- {x}" for x in fmt) + "\n") if fmt else ""
    return PROMPT.format(me=me, who=who, now=now, rules=rules, material=material[-9000:] or "(nothing)",
                         said=said or "(nothing)", chat=chat or "(nothing)", incoming=incoming[:900], draft=draft, fmt=fmt_note)


def parse(raw: str) -> list[dict]:
    """The problems found: [{rule, where, fix, before}]. Nothing wrong or unreadable output gives []: better to send the first
    draft than to change it blindly."""
    text = (raw or "").strip()
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return []
    if not isinstance(data, dict) or data.get("ok", True) is True:
        return []
    out = []
    for p in data.get("problems") or []:
        if isinstance(p, dict) and str(p.get("where") or "").strip():
            out.append({"rule": str(p.get("rule", "?")), "where": str(p["where"]).strip(),
                        "fix": str(p.get("fix") or "delete").strip() or "delete", "before": str(p.get("before") or "").strip()})
    return out


# Rules 1 to 6 (repeating, asking again, closing lines, reporting, reminding) only count if it was said before. The model has to
# quote that earlier line, and code checks it against the chat log: no match, no violation.
REPEAT_RULES = frozenset({"1", "2", "3", "4", "5", "6"})


_PREFIX = re.compile(r"^\s*(?:\d{1,2}-\d{1,2}\s+)?(?:\d{1,2}:\d{2}\s*)?(?:[^:\s][^:\n]{0,19}:\s)?")


def _squash(t: str) -> str:
    return re.sub(r"[\W_]+", "", t or "").lower()


def _found(quote: str, text: str) -> bool:
    """Is the quote in the text, ignoring time, speaker and punctuation? Small differences are fine: matching runs of at
    least four characters have to add up to three quarters of the quote."""
    q = _squash(_PREFIX.sub("", quote or ""))
    t = _squash(text)
    if len(q) < 4:
        return False
    if q in t:
        return True
    if len(q) < 10:
        return False
    from difflib import SequenceMatcher
    need = len(q) * 0.75
    for i in range(0, max(1, len(t) - len(q) + 1), 3):
        sm = SequenceMatcher(None, q, t[i:i + len(q) + 8], autojunk=False)
        if sum(b.size for b in sm.get_matching_blocks() if b.size >= 4) >= need:
            return True
    return False


def drop_unproven(problems: list[dict], earlier: str, own_recent: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Returns (kept, dropped). earlier: what the character said plus the recent chat, as shown to the reviewer.
    own_recent: the character's last messages (oldest first). Rule 5 only looks at the last three and rule 4 only at the last
    one; without own_recent everything is checked against earlier."""
    keep, dropped = [], []
    for p in problems:
        nums = set(re.findall(r"\d+", p.get("rule", "")))
        if nums and nums <= REPEAT_RULES:
            where = earlier
            if own_recent is not None and nums <= {"4", "5"}:
                where = "\n".join(own_recent[-1:] if nums == {"4"} else own_recent[-3:])
            if not _found(p.get("before", ""), where):
                dropped.append(p)
                continue
        keep.append(p)
    return keep, dropped


def describe(problems: list[dict]) -> list[str]:
    return [f"rule {p['rule']} “{p['where'][:80]}” -> {p['fix'][:80]}" for p in problems]


def only_deletions(problems: list[dict]) -> bool:
    return all(p["fix"].lower().startswith("delete") for p in problems)


def delete_parts(reply: str, problems: list[dict]) -> str | None:
    """Remove the quoted words from the reply. Returns None if one is not found (then it needs a rewrite)."""
    out = reply
    for p in problems:
        where = p["where"].strip(" “”\"'")
        if where not in out:
            return None
        out = out.replace(where, "", 1)
    lines = [re.sub(r" {2,}", " ", re.sub(r"^[\s,.;:]+|[\s,;:]+$", "", ln)) for ln in out.splitlines()]
    return "\n".join(ln for ln in lines if re.search(r"\w", ln))


def rule_title(rules: str, number: str) -> str:
    """First sentence of rule n, used to tell the next turn which rule was broken. "" if there is none."""
    m = re.search(rf"^\s*{re.escape(str(number))}\.\s*(.+)$", rules, re.M)
    if not m:
        return ""
    return re.split(r"[.;:](?:\s|$)", m.group(1).replace("**", ""), maxsplit=1)[0][:120]


def feedback_note(hits: list[dict]) -> str:
    """Tells the character what the review just held back.
    hits: [{where, why}]. The other person never saw those words, so do not repeat the mistake and do not mention them."""
    if not hits:
        return ""
    items = "; ".join(f"“{h['where'][:120]}” ({h['why']})" if h.get("why") else f"“{h['where'][:120]}”" for h in hits)
    return (f"[You just held back] {items}. These words were removed before sending and nobody saw them. "
            "Do not make the same mistake this time, and do not mention them.")


THIN_WORDS = 3  # fewer words than this after deleting ("yeah", "ok then"): too thin, rewrite instead


def too_thin(before: str, after: str) -> bool:
    """Deleted too much: nothing is left, or a proper message shrank to a word or two."""
    def words(t: str) -> int:
        return len(re.findall(r"[\w']+", t))
    left = words(after)
    return left == 0 or (left < THIN_WORDS and words(before) >= THIN_WORDS * 2)


def rewrite_note(reply: str, problems: list[dict], must_reply: bool = False) -> str:
    """Appended to the prompt when the chat model rewrites the reply in character.
    must_reply: deleting would leave next to nothing, so it has to find other words instead of staying silent."""
    items = "\n".join(f"- “{p['where']}”: {p['fix']}" for p in problems)
    keep = ("Simply deleting these would leave almost nothing. Do not go silent: respond to what they said in other words "
            "(one or two sentences) without the parts listed above.\n" if must_reply else "")
    return (f"[Rewrite] You were about to send: “{reply[:900]}”\nThese parts need fixing first:\n{items}\n{keep}"
            "Change only these parts and keep the rest as it is: nothing new, no change of topic. If they asked you something, "
            "you must answer. Output only the message to send.")
