"""Owner commands.

Prevents the character from merely pretending to message someone in the owner's chat without actually sending anything.
Lets the owner speak naturally while the character translates requests (muting someone, reaching out, apologizing, etc.) into real actions.

In direct chat with the owner, the character can emit command lines that the code executes, returning the result so the character can report back -- just like [[search: x]] and [[open: x]].
Command syntax is strictly internal between the model and the code:
  [[tell: who | what]]           Send a message now in the character's voice conveying the required point
  [[contact: who | what | when]] Reach out later (saved as a standing rule kind=reach with earliest time at; executed by life rhythm)
  [[mute: who | until]]          Block replies in code: read but do not reply to their direct messages or group @-mentions (kind=mute)
  [[unmute: who]]
  [[tasks]]                      List assigned tasks and their outcomes
Executed actions are tracked in the order ledger (state store orders.book): what was sent, whether they replied, and what they said, reporting back to the owner when a reply arrives."""
from __future__ import annotations

import re
from datetime import datetime

from aichar.core.terms import mentions

ORDER = re.compile(r"(?i)\[\[\s*(tell|contact|mute|ignore|unmute|tasks|draw)\s*(?::\s*([^\]]*))?\]\]")
BOOK_KEY = "orders.book"
BOOK_MAX = 30
REPORT_WITHIN_H = 24  # Report the recipient's reply to the owner only if it arrives within this window after sending

RULE = ("[What you can do for $OWNER] (only when $OWNER writes in direct chat) When $OWNER asks for one of these, put the command on a line of its own in your reply. "
        "The program really does it and gives you the result, and then you answer $OWNER based on it. $OWNER can put it any way (plain words, nicknames, “her”); you decide whether something is wanted and which one:\n"
        "[[tell: who | what to get across]] write to someone now, with the full meaning (example: [[tell: NeMo | apologise for forgetting to remind him to study yesterday, sincerely]]);\n"
        "[[contact: who | what about | when]] get in touch with someone later (time as YYYY-MM-DD HH:MM, empty if none was given);\n"
        "[[mute: who | until when]] only when $OWNER clearly wants you to ignore someone (empty if no time was given); if $OWNER is only complaining, ask first whether they mean it;\n"
        "anything conditional that has not happened (“if he writes to you, say...”), things you are told not to say, and things taken back are not for now: no command, a short “ok” is enough;\n"
        "[[unmute: who]]; [[tasks]] when $OWNER asks how things you were asked to do are going.\n"
        "“who” can be a name, nickname or account; if you are not sure who is meant, ask $OWNER first.{draw}"
        "Without a command nothing happens: unless the program gave you a result, never say “sent it”, “told them”, “on it” or “they haven't answered”, "
        "and never pretend to talk to someone else in this chat (nothing like “(switching to someone)”).")
SEND_PROMPT = ("{owner} wants you to write to {who} and get this across: {intent}. Write to {who} now, "
               "in your own voice, like any other text, one or two sentences. What {owner} wants said has to be in there (really apologise, really comfort). "
               "Do not say {owner} sent you (unless {owner} wants you to), and do not make up things that did not happen.")
REPORT_PROMPT = ("You wrote “{sent}” to {who} for {owner}, and {who} just answered: “{reply}”. "
                 "Tell {owner} what {who} said, one or two sentences, faithfully and without embellishing.")
_PENDING_CLAIM = re.compile(r"(?i)[(\[]\s*(?:switch(?:es|ing)?|chang(?:es|ing)|turn(?:s|ing)|mess?ag(?:es|ing)|text(?:s|ing)|writ(?:es|ing)|talk(?:s|ing)|direct chat)\s*(?:over\s*)?(?:to|with)?\s*[^)\]\n]{1,30}[)\]]")
_SENT_CLAIM = re.compile(r"(?i)\b(?:(?:just |already |i've |i )(?:sent|texted|messaged|told|asked) (?:it|that|him|her|them)\b|sent it\b|(?:he|she|they) (?:hasn'?t|haven'?t|didn'?t) (?:answer|repl|writ)\w*"
                         r"|(?:he|she|they)(?:'s| has|'ve| have)? (?:answered|replied|wrote back)\b|no (?:reply|answer) (?:yet|from)\b|on it\b|doing it (?:now|right now)\b|(?:i'?ll|i'm going to|gonna) (?:text|message|tell|ask|write to) (?:him|her|them) (?:now|right now|right away)\b)")


DRAW_RULE = ("\n[[draw: what]] only when $OWNER clearly asks you to draw or take a picture of something in these last messages, or says they want to see something (if not, do not draw and do not offer it; "
             "the command is ignored then). Describe the picture (example: [[draw: the crooked maple by the river this afternoon, watercolour]]). You then really draw it, and it is sent by itself a minute or two later. "
             "Without this command nothing was drawn: do not say it is done, and never type “[image]”. "
             "You draw by hand, so say “draw”, not “generate” or “render”. "
             "Use it too when $OWNER asks for a photo or a selfie, written as [[draw: ..., photo]] (it comes out like a phone photo); "
             "then say you are taking one (“sure, one sec”) instead of drawing.")  # Asking for a photo also counts as an image generation request
NO_DRAW = "\nYou cannot send pictures or draw right now. If $OWNER wants to see something, say so honestly; you can describe it in words. Never type “[image]” to pretend you sent one."
# Catch literal "[image]" text emitted by the character to pretend it sent a picture
_PLACEHOLDER = re.compile(r"(?i)\[(?:image|sticker|file|voice message|video|shared|photo|picture|gif)[^\]\n]{0,200}\]")


def rule(can_draw: bool) -> str:
    return RULE.format(draw=DRAW_RULE if can_draw else NO_DRAW)


def drop_placeholders(text: str) -> str:
    """Strip literal placeholder tags like "[image]" or "[sticker]" typed by the character, dropping lines that become empty."""
    lines = []
    for ln in (text or "").splitlines():
        cleaned = _PLACEHOLDER.sub("", ln).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def has_placeholder(text: str) -> bool:
    return bool(_PLACEHOLDER.search(text or ""))


def find_orders(text: str) -> list[tuple[str, list[str]]]:
    """Parse command lines from a reply as [(command, [args...])], treating "ignore" aliases as mute."""
    out = []
    for m in ORDER.finditer(text or ""):
        name = m.group(1).lower()
        name = "mute" if name == "ignore" else name
        args = [a.strip() for a in re.split(r"[|\uff5c]", m.group(2) or "")]
        out.append((name, args))
    return out


def strip_orders(text: str) -> str:
    return ORDER.sub("", text or "").strip()


def role_play(text: str) -> str:
    """Detect stage-direction phrases like "(switches to NeMo)" pretending to talk to someone else; return the matched text or empty string."""
    m = _PENDING_CLAIM.search(text or "")
    return m.group(0) if m else ""


def send_claim(text: str) -> str:
    """Detect claims that it already sent a message, reached out, or got no reply; return the matched text."""
    m = _SENT_CLAIM.search(text or "")
    return m.group(0) if m else ""


def drop_role_play(text: str) -> str:
    return "\n".join(ln for ln in (text or "").splitlines() if ln.strip() and not role_play(ln))


def resolve(name: str, people: list[tuple[str, list[str]]]) -> tuple[str, str] | str:
    """Resolve "who" -> (account_id, display_name). Returns "none" if unmatched, or "many:name1/name2" if ambiguous."""
    name = (name or "").strip().strip("@").strip()
    if not name:
        return "none"
    digits = re.sub(r"\D", "", name)
    if digits and len(digits) >= 5:
        for acct, names in people:
            if acct == digits:
                return acct, names[0] if names else acct
        return digits, digits
    low = name.lower()
    if low in ("he", "him", "she", "her", "they", "them", "someone", "who"):
        return "none"
    exact = [(a, n) for a, n in people if any(x.lower() == low for x in n)]
    if len(exact) == 1:
        return exact[0][0], exact[0][1][0]
    part = exact or [(a, n) for a, n in people if any(mentions(low, x) or mentions(x, low) for x in n)]
    if not part and len(low) >= 3:  # a short form: "Rob" for Robin
        part = [(a, n) for a, n in people if any(w.startswith(low) for x in n for w in x.lower().split())]
    if len(part) == 1:
        return part[0][0], part[0][1][0]
    if len(part) > 1:
        return "many:" + "/".join(n[0] for _, n in part[:4])
    return "none"


def until_of(text: str) -> str:
    text = (text or "").strip()
    return text if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", text) else ""


def book_line(e: dict, tz) -> str:
    when = datetime.fromisoformat(e["at"]).astimezone(tz).strftime("%m-%d %H:%M")
    state = (f"they answered “{e['reply'][:120]}”" if e.get("reply") else "they have not answered") if e.get("sent") else e.get("status", "")
    return f"- {when} {e['kind']} {e['name']}: {e.get('intent', '')[:90]}" + (
        f" -> sent “{e['sent'][:120]}”, {state}" if e.get("sent") else f" -> {state}")
