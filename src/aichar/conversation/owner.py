"""Owner direct-chat mixin: known contacts, contact facts, promises, owner-assigned tasks (outreach, drawing, sending files), and status reports.

Inherited by ConversationService."""
from __future__ import annotations

from .common import *  # noqa: F401,F403 (re-exports shared imports and constants from common)


_ORDERISH = re.compile(r"(?i)\b(?:tell|ask|go|find|text|message|write|send|say|apologi[sz]e|sorry|pass|let|comfort|cheer|remind|check|ignore|mute|talk|contact)\b")
_NO_ORDER = re.compile(r"(?i)\b(?:unsent|unsend|deleted|recalled|removed|took (?:it )?back)\b")
_DRAW_AGAIN = re.compile(r"(?i)\bagain\b|\banother\b|\b(?:one|two|few|some) more\b|\bmore (?:drawings|sketches|pictures)\b|\bredo\b|\bnew one\b|\bdifferent\b")
_MISSED_PROMPT = """{owner} said something to {me} in a chat. Decide whether {owner} wants {me} to **go and do** something involving another person **right now**.
People they know: {people}
Chat before this:
{talk}
{owner} just said: {text}
It is now {now}.
If so, output only one command line (or two):
[[tell: who | what to get across]] write to this person now (apologise, ask, pass something on, comfort them...). Include the full meaning; if {owner} said something like "don't say I asked", include that too
[[contact: who | what about | YYYY-MM-DD HH:MM]] {owner} said to do it later or at a certain time
[[mute: who | until when]] {owner} clearly wants {me} to ignore this person ("ignore Jules", "don't answer him for a couple of days"); leave the time empty if none was given
[[unmute: who]]
**Not** to be done, output "none": {owner} only talks about what someone is like, complains or rants ("so annoying, I don't even want to talk to him" is about {owner});
something conditional that has not happened ("if he writes to you, tell him...", "once he answers, tell him..."); telling {me} not to say something or not to tell someone yet; asking whether {me} did it or whether they answered; taking it back ("never mind"); something {me} already did earlier in the chat.
If in doubt, output "none"."""


class OwnerMixin:
    async def _people_aliases(self, platform: str) -> list[tuple[str, list[str]]]:
        """Known people: [(account_id, [all_used_names])], including direct-chat aliases, group display names, and nicknames (up to 5)."""
        people = self._advisor.people(platform)[:30]
        try:
            used = await self._messages.names_by_sender()
        except Exception:
            log.exception("Failed to look up past names; using current name only")
            used = {}
        return [(acct, list(dict.fromkeys([name, *used.get(acct, [])]))[:5]) for acct, name in people]

    async def _known_people(self, platform: str) -> str:
        """Known people with all names they have used, so any name the owner uses can be matched."""
        return ", ".join(f"{'/'.join(names)} ({acct})" for acct, names in await self._people_aliases(platform))

    async def _contact_facts(self, msg: InboundMessage, history: list) -> str:
        """When the owner mentions a known person in direct chat, or the character recently direct-chatted with someone,
        surface the factual direct-chat history -- last message sent, whether they replied, and what they said.
        Without these facts, the model fabricates replies. Because the owner may use pronouns instead of names,
        also include anyone the character direct-chatted with in the last 3 hours."""
        if not hasattr(self._advisor, "people"):
            return ""
        topic = " ".join([msg.text, *(h.text for h in history[-8:] if h.role == "user")]).lower()
        now = self._clock.now()
        aliases = dict(await self._people_aliases(msg.chat.platform))
        picked: list[tuple[str, str]] = []  # (account_id, display_name)
        for acct, names in aliases.items():
            hit = next((n for n in names if orders_mod.mentions(n, topic)), "")
            if hit and acct != msg.sender_id:
                picked.append((acct, hit))
        try:
            recent = await self._messages.chats_since(msg.chat.platform, self._clock.utcnow() - timedelta(hours=3),
                                                      role="assistant", chat_type="private")
        except Exception:
            recent = []
        for chat, _ in recent:
            if chat.chat_id != msg.sender_id and chat.chat_id in aliases and chat.chat_id not in dict(picked):
                picked.append((chat.chat_id, aliases[chat.chat_id][0]))
        lines = []
        for acct, hit in picked[:3]:
            try:
                rows = await self._messages.recent(ChatRef(msg.chat.platform, "private", acct), 8)
            except Exception:
                continue
            fmt = lambda m: f"{m.created_at.astimezone(now.tzinfo):%m-%d %H:%M} “{m.text[:120]}”".replace("\n", " / ")
            mine = [m for m in rows if m.role == "assistant"]
            theirs = [m for m in rows if m.role == "user"]
            if not mine and not theirs:
                lines.append(f"- {hit}: you have never had a direct chat")
                continue
            part = [f"your last message to {hit}: {fmt(mine[-1])}" if mine else f"you never wrote to {hit} first"]
            if theirs and (not mine or theirs[-1].id > mine[-1].id):
                part.append(f"{hit} then said: {fmt(theirs[-1])}")
            elif mine:
                part.append(f"{hit} has not answered since")
            if theirs and mine and theirs[-1].id < mine[-1].id:
                part.append(f"{hit} said earlier: {fmt(theirs[-1])}")
            lines.append("- " + "; ".join(part))
        if not lines:
            return ""
        return ("[Facts about your direct chats with these people] (if $OWNER asks whether you wrote to them, what they said, whether they answered or what you "
                "talked about, answer only from this: if they did not answer, say so; do not invent what they said or claim talks that never happened)\n"
                + "\n".join(lines))

    def _promise_check(self, msg: InboundMessage) -> str:
        """Reminder when the owner tells the character to reach out to someone: it cannot do so ad hoc;
        only contact tasks recorded in standing rules actually run. Do not say "I'll go now" without a task."""
        if self._rules is None or not _GO_FIND.search(msg.text):
            return ""
        tasks = self._rules.reach_tasks(due_only=False)
        listed = ("[People you still have to contact] (the program does this when the time comes): " + "; ".join(
            t["text"] + (f" (after {t['at']})" if t.get("at") else "") for t in tasks)) if tasks else \
            "[Reminder] You have no one left to contact."
        # The life-rhythm scheduler waits until the next tick (up to 10 min); use a command to send immediately
        return listed + " If $OWNER wants you to do it now, write [[tell: who | what to get across]] and the program sends it at once. Without the command, do not say you are on it or that you sent it."

    # ------------------------------------------------------------------ Owner commands
    def _claim_backed(self, text: str, content: str) -> bool:
        """Saying "they replied / didn't reply" is grounded if backed by direct-chat facts; claiming "sent / going now" requires an action actually executed this turn."""
        claim = orders_mod.send_claim(strip_commands(text))
        return bool(re.search(r"(?i)\b(?:answered|replied|wrote back|said|no (?:reply|answer)|hasn'?t|haven'?t|didn'?t)\b", claim)) and "[Facts about your direct chats with these people]" in content

    async def _missed_orders(self, msg: InboundMessage, history: list, check: bool = False) -> str:
        """When the owner mentions a known person and appears to delegate a task, but the character omitted a command:
        verify with a small model and return the command line if action is needed, or empty otherwise.
        Prevents promising "sure, I'll tell them" without actually doing anything."""
        if not hasattr(self._advisor, "people") or not _ORDERISH.search(msg.text) or not self._router.has_route("owner_rules"):
            return ""
        known = await self._people_aliases(msg.chat.platform)
        people = [(a, n) for a, n in known if any(orders_mod.mentions(x, msg.text) for x in n)]
        if check:  # Character wrote a command to verify; pass all known people in case the owner only used a pronoun
            people = people or known
        if not people:
            return ""
        owner, me = self._prompts.persona.owner_title or "the owner", self._prompts.persona.name
        talk = "\n".join(f"{owner if h.role == 'user' else me}: {h.text[:240]}".replace("\n", " / ") for h in history[-6:] if h.text.strip())
        try:
            r = await self._router.complete("owner_rules", [ChatMessage("user", _MISSED_PROMPT.format(
                owner=owner, me=me, talk=talk or "(nothing)", text=msg.text[:300], people=", ".join("/".join(n) for _, n in people),
                now=f"{self._clock.now():%Y-%m-%d %H:%M}"))])
        except AllModelsFailed:
            return ""
        found = [m.group(0) for m in orders_mod.ORDER.finditer(r.text) if m.group(1) in ("tell", "contact", "mute", "ignore", "unmute")]
        if not found:
            return ""
        log.info("No command written; verification found action to run: %s", found)
        return "\n".join(found[:2])

    async def _after_orders(self, msg: InboundMessage, prompt: list, text: str):
        """Execute commands in the reply and pass the results back for a follow-up answer. Returns (new_prompt, new_result), or None if the model fails."""
        results = await self._run_orders(msg, orders_mod.find_orders(text), taken="[Work]" in prompt[-1].content)
        prompt = [*prompt[:-1], ChatMessage(prompt[-1].role, (
            f"{prompt[-1].content}\n[You just did what $OWNER asked]\n{results}\n"
            "Tell $OWNER based on these results (what was sent, or honestly that it did not work, or ask what is missing), in one or two sentences. Do not write another [[...]] command."))]
        try:
            return prompt, await self._router.complete(TASK_CHAT_REPLY, prompt)
        except AllModelsFailed as e:
            log.error("Failed to generate reply after running commands; skipping reply: %s", e)
            self._gen_failed = True
            return None

    async def _no_fake_send(self, msg: InboundMessage, prompt: list, result):
        """Block and rewrite when the character claims "sent / going now / they didn't reply" without sending anything this turn; require a real command if action is needed, otherwise strip those lines."""
        import types

        said = strip_commands(result.text)
        claim = orders_mod.send_claim(said)
        log.info("Blocked false action claim chat=%s claim=%s", msg.chat.key, claim)
        retry = [*prompt[:-1], ChatMessage(prompt[-1].role, (
            f"{prompt[-1].content}\n[Rewrite] You were about to send: “{said[:500]}”\n"
            f"But you did not write to anyone this turn, so “{claim}” is an empty claim. If $OWNER wants you to do it now, output only one line "
            "[[tell: who | what to get across]] and the program really sends it. Otherwise be honest (not sent yet, or noted for later). Output only the message or the command."))]
        try:
            again = await self._router.complete(TASK_CHAT_REPLY, retry)
        except AllModelsFailed:
            again = None
        if again is not None and orders_mod.find_orders(again.text):
            return await self._after_orders(msg, retry, again.text)
        text = again.text if again is not None and again.text.strip() else said
        if orders_mod.send_claim(strip_commands(text)) and not self._claim_backed(text, prompt[-1].content):
            text = "\n".join(ln for ln in text.splitlines() if ln.strip() and not orders_mod.send_claim(ln))
            if not text.strip():  # Avoid an irrelevant fallback like "haven't sent it yet" when the owner wasn't asking for an action (e.g. "an admin recalled my message")
                text = "haven't sent it yet" if _ORDERISH.search(msg.text) and not _NO_ORDER.search(msg.text) else said
        return retry, types.SimpleNamespace(text=text, model_name=getattr(again or result, "model_name", ""))

    async def _run_orders(self, msg: InboundMessage, orders: list, taken: bool = False) -> str:
        """Execute commands: send message, schedule task, mute/unmute, or list tasks. Returns results for the character (one per line), up to 3 per turn."""
        people = await self._people_aliases(msg.chat.platform) if hasattr(self._advisor, "people") else []
        owner = self._prompts.persona.owner_title or "the owner"
        lines = []
        for name, args in orders[:3]:
            log.info("Owner command %s %s", name, args)
            if name == "tasks":
                lines.append(await self._task_list())
                continue
            if name == "draw":
                lines.append(await self._order_draw(msg, " | ".join(a for a in args if a), taken))
                continue
            who = args[0] if args else ""
            target = orders_mod.resolve(who, people)
            if target == "none":
                lines.append(f"- {name} “{who}”: not clear which of the people you know this is, not done. Ask {owner} who it is (name or account)")
                continue
            if isinstance(target, str):
                lines.append(f"- {name} “{who}”: several people match ({target[5:]}), not done. Ask {owner} which one")
                continue
            acct, display = target
            if self._prompts.is_owner(msg.chat.platform, acct):
                lines.append(f"- {name} “{who}”: that is {owner}, not done")
                continue
            arg = args[1] if len(args) > 1 else ""
            if name == "tell":
                lines.append(await self._order_send(msg.chat.platform, acct, display, arg))
            elif name == "contact":
                at = orders_mod.until_of(args[2] if len(args) > 2 else "")
                self._rules.add(f"Contact {display}: {arg or 'say hello'}", "reach", acct, at=at)
                await self._book_add({"kind": "contact", "to": acct, "name": display, "intent": arg,
                                      "status": f"noted, will do it {'after ' + at if at else 'later'}"})
                lines.append(f"- contact {display}: noted, the program will send it {'after ' + at if at else 'in a while'} (not sent yet)")
            elif name == "mute":
                until = orders_mod.until_of(arg)
                self._rules.add(f"Ignore {display}", "mute", acct, until)
                await self._book_add({"kind": "mute", "to": acct, "name": display, "intent": until or "for good",
                                      "status": "blocked"})
                lines.append(f"- mute {display}: done, you will see messages from {display} but not answer" + (f", until {until}" if until else ", until $OWNER lifts it"))
            elif name == "unmute":
                done = self._rules.unmute(acct)
                lines.append(f"- unmute {display}: " + ("lifted" if done else "was not muted"))
        return "\n".join(lines) or "- nothing was done"

    async def _drawing_note(self, chat: ChatRef) -> str:
        if not self._can_draw() or not hasattr(self._work, "drawing_note"):
            return ""
        try:
            return await self._work.drawing_note(chat)
        except Exception:
            log.exception("Failed to query in-progress drawings")
            return ""

    async def _drawn_note(self, msg: InboundMessage, history: list, unprompted: bool) -> str:
        """Drawings the character has actually created and sent."""
        if unprompted or self._work is None or not hasattr(self._work, "drawn_note"):
            return ""
        try:
            return await self._work.drawn_note(msg.chat, msg.text, history)
        except Exception:
            log.exception("Failed to query sent drawings")
            return ""

    def _can_draw(self) -> bool:
        return self._work is not None and bool(getattr(self._work, "can_draw", lambda: False)())

    async def _order_draw(self, msg: InboundMessage, what: str, taken: bool = False) -> str:
        chat = msg.chat
        if taken:  # A work task was already accepted from the owner this turn; do not start a second drawing
            return "- draw: you already took this on a moment ago, no need to draw it again. A short “ok” is enough"
        if self._can_draw() and hasattr(self._work, "owner_wants"):
            # Skip drawing even if a command was emitted when the owner did not ask to see one
            history = await self._messages.recent(chat, 12)
            try:
                wanted = await self._work.owner_wants(history, msg.text, what)
            except Exception:
                log.exception("Failed to check if owner wants a drawing; skipping")
                wanted = False
            if not wanted:
                return "- draw: $OWNER did not ask for a drawing or say they want to see anything, so nothing was drawn. Do not mention drawing or sending one this turn, just answer what $OWNER said"
        if not self._can_draw():
            return "- draw: drawing is switched off. Say honestly that you cannot send pictures right now; you can describe it in words"
        try:
            # Do not duplicate an in-progress drawing unless the owner explicitly asks for another one
            again = bool(_DRAW_AGAIN.search(msg.text or ""))
            return await self._work.draw_for_owner(chat, what, again=again)
        except Exception:
            log.exception("Failed to record drawing task")
            return "- draw: that failed. Say honestly that you cannot draw right now"

    async def _order_send(self, platform: str, acct: str, name: str, intent: str) -> str:
        owner = self._prompts.persona.owner_title or "the owner"
        if not intent:
            return f"- tell {name}: nothing was given to say, not sent. Ask {owner} what to say"
        now = self._clock.utcnow()
        for e in reversed(await self._book()):
            if (e["kind"] == "tell" and e["to"] == acct and e.get("intent") == intent and e.get("sent")
                    and (now - datetime.fromisoformat(e["at"])).total_seconds() < 600):
                return f"- tell {name}: you already sent this a few minutes ago (“{e['sent']}”), not sent again"
        chat = ChatRef(platform, "private", acct)
        text = await self._speak(chat, name, orders_mod.SEND_PROMPT.format(owner=owner, who=name, intent=intent))
        if not text:
            if self._turns.busy(chat.key):
                self._rules.add(f"Contact {name}: {intent}", "reach", acct)
                return f"- tell {name}: {name} is talking to you right now, so it did not fit in; saved as a task, the program sends it in a while"
            return f"- tell {name}: not sent (network or model error). Tell {owner} honestly that it did not go out"
        await self._book_add({"kind": "tell", "to": acct, "name": name, "intent": intent, "sent": text})
        return f"- sent to {name}: “{text}”"

    async def note_task_sent(self, chat: ChatRef, name: str, task: str) -> None:
        """Record a completed life-rhythm contact task in the command log so the owner can be notified when the recipient replies."""
        rows = await self._messages.recent(chat, 3)
        sent = next((m.text for m in reversed(rows) if m.role == "assistant"), "")
        if sent:
            await self._book_add({"kind": "contact", "to": chat.chat_id, "name": name, "intent": task, "sent": sent})

    async def _book(self) -> list[dict]:
        if self._state is None:
            return []
        try:
            return list(await self._state.get(orders_mod.BOOK_KEY, []) or [])
        except Exception:
            log.exception("Failed to read command log")
            return []

    async def _book_add(self, entry: dict) -> None:
        if self._state is None:
            return
        book = await self._book()
        book.append({"at": self._clock.utcnow().isoformat(), "reply": "", "reported": False, **entry})
        await self._state.set(orders_mod.BOOK_KEY, book[-orders_mod.BOOK_MAX:], self._clock.now())

    async def _task_list(self) -> str:
        tz = self._clock.now().tzinfo
        lines = [f"- still to do: {t['text']}" + (f" (after {t['at']})" if t.get("at") else "")
                 for t in self._rules.reach_tasks(due_only=False)]
        lines += [f"- ignoring: {r['text']}" + (f" (until {r['until']})" if r["until"] else "")
                  for r in self._rules.active() if r["kind"] == "mute"]
        lines += [orders_mod.book_line(e, tz) for e in (await self._book())[-8:]]
        return "[Things $OWNER asked you to do]\n" + ("\n".join(lines) if lines else "- nothing at all")

    async def _note_order_reply(self, msg: InboundMessage) -> None:
        """When someone contacted on the owner's behalf replies, record it and report back to the owner after 30 seconds."""
        if self._prompts.is_owner(msg.chat.platform, msg.sender_id):
            return
        book = await self._book()
        now = self._clock.utcnow()
        hit = next((e for e in reversed(book) if e["to"] == msg.sender_id and e.get("sent") and not e.get("reply")
                    and (now - datetime.fromisoformat(e["at"])).total_seconds() < orders_mod.REPORT_WITHIN_H * 3600), None)
        if hit is None:
            return
        hit["reply"] = msg.text[:300]
        await self._state.set(orders_mod.BOOK_KEY, book, self._clock.now())
        task = asyncio.create_task(self._report_back(msg.chat, hit))
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    async def _report_back(self, chat: ChatRef, entry: dict) -> None:
        await self._clock.sleep(30)  # Wait for the other person to finish sending their messages
        owner_id = self._prompts.owner_ids.get(chat.platform)
        if not owner_id:
            return
        since = datetime.fromisoformat(entry["at"])
        rows = [m for m in await self._messages.recent(chat, 10) if m.role == "user" and m.created_at >= since]
        reply = " / ".join(m.text for m in rows[:4]) or entry["reply"]
        owner = self._prompts.persona.owner_title or "the owner"
        try:
            text = await self._speak(ChatRef(chat.platform, "private", owner_id), owner,
                                     orders_mod.REPORT_PROMPT.format(owner=owner, who=entry["name"],
                                                                     sent=entry["sent"][:200], reply=reply[:400]))
        except Exception:
            log.exception("Failed to report recipient reply to owner")
            text = ""
        log.info("Recipient replied to owner-requested message to=%s told_owner=%s", entry["to"], bool(text))
