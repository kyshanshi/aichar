"""Draft review (review = unified): check drafts against the rule list, feed blocked lines back to the next turn, and run real lookups when the character claims it checked without checking.

Mixin inherited by ConversationService."""
from __future__ import annotations

from .style import drop_dead_talk
from .common import *  # noqa: F401,F403 (re-exports shared imports and constants from common)


# When the user asks the character about itself, exempt rules 1, 3, 5 (repetition/self-mention/self-report) and 19 (treating think-first pass notes as user requests)
# Otherwise stripping those lines would leave almost nothing
_ABOUT_SELF = re.compile(r"(?i)\bintroduce yourself\b|\b(?:tell me|talk) (?:more )?about (?:yourself|you)\b|\bwhat are you like\b|\bwhat kind of (?:person|guy|girl) are you\b"
                        r"|\bwhat do you (?:usually |normally )?do (?:all day|every day|for fun|usually|in your free time)\b|\bso short\b|\btoo short\b|\b(?:say|tell me) (?:a bit )?more\b")


def not_about_self(incoming: str, problems: list[dict]) -> list[dict]:
    if not _ABOUT_SELF.search(incoming or ""):
        return problems
    return [p for p in problems if not (re.fullmatch(r"\D*(?:1|3|5|19)\D*", str(p.get("rule") or "")))]


class ReviewMixin:
    def _remember_blocked(self, chat: ChatRef, problems: list[dict], rules: str) -> None:
        """Record lines blocked by draft review this turn (skip formatting fixes, which are handled by code rather than character habits)."""
        now = self._clock.utcnow().timestamp()
        kept = [h for h in self._blocked.get(chat.key, []) if now - h["at"] <= FEEDBACK_WINDOW_S]
        for p in problems:
            if p.get("rule") == "format" or not p.get("where") or re.search(r"(?<!\d)15(?!\d)", str(p.get("rule"))):
                # Do not feed back rule 15 (nonexistent drawings): quoting it would remind the character about it on the next turn
                continue
            kept.append({"at": now, "where": p["where"].strip(" “”\"'"),
                         "why": review_mod.rule_title(rules, p["rule"])})
        self._blocked[chat.key] = kept[-FEEDBACK_KEEP:]

    def _feedback_note(self, chat: ChatRef) -> str:
        now = self._clock.utcnow().timestamp()
        hits = [h for h in self._blocked.get(chat.key, []) if now - h["at"] <= FEEDBACK_WINDOW_S]
        return review_mod.feedback_note(hits)

    async def _unified_review(self, msg: InboundMessage, history: list, prompt: list, reply: str,
                              proactive: bool = False) -> str:
        """Run draft review on the first draft against config/reply_rules.md, fixing violations at most once.
        On error, send the first draft; when the user is asking something, never reduce the reply to empty. Returns text to send (empty = skip this turn).
        proactive: character initiated unprompted; if deletion leaves nothing or a stub, skip sending."""
        persona = self._prompts.persona.name
        # If the owner asks about the server in direct chat and the character claims it checked without checking, run the actual check first
        if (lookup_claim(reply) and self._tools is not None and self._tools.wants(msg, history)
                and not any(mark in prompt[-1].content for mark in EVIDENCE_MARKS)):
            before = reply
            reply = await self._no_fake_lookup(msg, history, prompt, reply)
            turnlog.note("claimed a lookup that did not happen: looking it up for real", before=before, after=reply)
            if not reply:
                return ""
        rules = review_mod.load_rules(self._cfg.review_rules_file)
        if not rules:
            log.warning("Cannot read reply rule list %s; skipping draft review", self._cfg.review_rules_file)
            return reply
        now = self._clock.now()
        content = prompt[-1].content
        material = content.split("[Current situation]", 1)[1] if "[Current situation]" in content else ""
        try:
            own = await self._messages.own_since(self._clock.utcnow() - timedelta(hours=CHECK_HOURS), 20)
        except Exception:
            own = []
        said = "\n".join(f"{m.created_at.astimezone(now.tzinfo):%H:%M} {drop_dead_talk(m.text)[:180]}".replace("\n", " / ")
                         for m in own if drop_dead_talk(m.text).strip())
        who = msg.sender_name or "them"
        chat = "\n".join(
            f"{h.created_at.astimezone(now.tzinfo):%H:%M} {persona if h.role == 'assistant' else (h.sender_name or who)}: "
            f"{h.text[:500]}".replace("\n", " / ") for h in history[-14:] if h.text.strip())
        fmt = format_problems(reply, max_chars=self._cfg.max_reply_chars,
                              own_recent=[h.text for h in history if h.role == "assistant"],
                              allow_actions="[Parenthesis actions]" in content)
        incoming = msg.text
        if proactive:
            incoming = (f"({who} has not said anything just now. The draft below is {persona} writing to {who} first, not answering anyone. "
                        f"Look closely at whether it asks {who} something already said or answered, nags, or repeats news about {persona} or things already shared in the last hours.)")
        check = review_mod.build_prompt(me=persona, who=who, now=f"{now:%m-%d %H:%M}", rules=rules, material=material,
                                        said=said, chat=chat, incoming=incoming, draft=reply, fmt=fmt)
        task = review_mod.TASK_REVIEW if self._router.has_route(review_mod.TASK_REVIEW) else TASK_CHAT_REPLY
        try:
            result = await self._router.complete(task, [ChatMessage("user", check)])
        except AllModelsFailed:
            turnlog.note("review: call failed, sending the first draft")
            return reply
        problems = not_about_self(msg.text, review_mod.parse(result.text))
        problems, unproven = review_mod.drop_unproven(
            problems, said + chr(10) + chat, [h.text for h in history if h.role == "assistant"][-3:])  # Repetition flags must match an actual prior quote
        if unproven:
            turnlog.note("review: never said before, dropped", problems=review_mod.describe(unproven))
        # Include code-detected formatting issues missed by draft review and hand off to rewrite
        if fmt and not problems:
            problems = [{"rule": "format", "where": reply[:120], "fix": "change to something that reads like a normal text message: " + "; ".join(fmt)}]
        if not problems:
            turnlog.note("review: nothing wrong")
            return reply
        found = review_mod.describe(problems)
        fixed = review_mod.delete_parts(reply, problems) if review_mod.only_deletions(problems) and not fmt else None
        how = "deleted parts"
        # Over-deleted: result is empty or only a one- or two-word stub
        # If the user sent more than a bare acknowledgment, rewrite to rephrase rather than just deleting; fall back to the trimmed text on failure
        ack = proactive or _is_ack(msg.text or "")  # Proactive turn with no one waiting: if review empties it, skip sending
        thin = ""
        if fixed is not None and proactive and review_mod.too_thin(reply, fixed):
            log.info("Proactive draft too thin after review deletions; skipping chat=%s issues=%s", msg.chat.key, "; ".join(found))
            turnlog.note("review: too little left of a message nobody is waiting for, not sending it", problems=found, before=reply, after=fixed)
            self._remember_blocked(msg.chat, problems, rules)
            return ""
        if fixed is not None and not ack and review_mod.too_thin(reply, fixed):
            thin, fixed, how = fixed, None, "too little left, rewriting"
        if fixed is None:  # Rephrasing needed: have the chat model revise once in character with the full prompt
            how = how if thin else "rewrite"
            note = review_mod.rewrite_note(reply, problems, must_reply=bool(thin))
            retry = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n{note}")]
            try:
                fixed = self._tidy(msg, (await self._router.complete(TASK_CHAT_REPLY, retry)).text)
            except AllModelsFailed:
                turnlog.note("review: rewrite failed, sending the first draft", problems=found)
                return reply
            # Hard guard: block rewrites that fabricate a lookup (e.g. claiming it checked tomorrow's weather)
            # If the rewrite introduces an unbacked lookup claim absent from the first draft, discard it and fall back to the trimmed or first draft
            if (_REWRITE_CLAIM.search(fixed) and not _REWRITE_CLAIM.search(reply)
                    and not any(mark in prompt[-1].content for mark in EVIDENCE_MARKS)):
                turnlog.note("review: the rewrite claims a lookup that did not happen, not used", problems=found, before=reply, after=fixed)
                return thin if thin.strip() else reply
        if not fixed.strip() or fixed.strip() == SKIP_TOKEN:
            if thin.strip():
                turnlog.note("review: too little left and the rewrite is empty, sending what is left", problems=found, before=reply, after=thin)
                self._remember_blocked(msg.chat, problems, rules)  # Only record blocked lines when they were actually withheld (not when falling back to the first draft)
                return thin
            if _asked(msg.text or "") or not ack:
                # If the user asked a question or said something substantive and review emptied the reply, send the first draft rather than ignoring them
                turnlog.note("review: nothing left but they expect an answer, sending the first draft", problems=found)
                return reply
            log.info("Skipping reply after draft review chat=%s issues=%s", msg.chat.key, "; ".join(found))
            turnlog.note("review: nothing left, staying silent this turn", problems=found)
            self._remember_blocked(msg.chat, problems, rules)
            return ""
        log.info("Draft review %s chat=%s issues=%s", how, msg.chat.key, "; ".join(found))
        turnlog.note(f"review: {how}", problems=found, before=reply, after=fixed)
        self._remember_blocked(msg.chat, problems, rules)
        return fixed

    async def _no_fake_lookup(self, msg: InboundMessage, history: list, prompt: list, reply: str) -> str:
        """Handle replies claiming a lookup when nothing was checked this turn. For server questions from the owner in direct chat, run the real check and re-answer;
        otherwise rewrite once and strip any remaining false-check lines. Returns text to send (possibly empty)."""
        claim = lookup_claim(reply)
        log.info("Blocked false lookup claim chat=%s claim=%s", msg.chat.key, claim)
        persona = self._prompts.persona.name
        if self._tools is not None and self._tools.wants(msg, history):
            found = await self._look_up(msg, history, force=True)
            if found and EVIDENCE_MARKS[0] in found:
                retry = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n{found}\n"
                                                                    "[Already checked] Answer directly this time, using what was found.")]
                try:
                    again = clean_reply(strip_commands((await self._router.complete(TASK_CHAT_REPLY, retry)).text),
                                        persona, self._cfg.max_reply_chars)
                    if again:
                        return again
                except AllModelsFailed:
                    pass
        retry = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n{fake_lookup_note(reply)}")]
        try:
            again = clean_reply(strip_commands((await self._router.complete(TASK_CHAT_REPLY, retry)).text),
                                persona, self._cfg.max_reply_chars)
        except AllModelsFailed:
            again = ""
        if again and not lookup_claim(again) and again.strip() != SKIP_TOKEN:
            return again
        kept = "\n".join(ln for ln in (again or reply).splitlines() if ln.strip() and not lookup_claim(ln))
        return kept or "haven't looked that up, not sure tbh"
