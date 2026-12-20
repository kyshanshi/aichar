"""Message recall: recall the character's own mistaken messages within two minutes, and update history when others recall theirs.

Mixin inherited by ConversationService."""
from __future__ import annotations

import json
from pathlib import Path

from . import lookback as lookback_mod
from .common import *  # noqa: F401,F403 (re-exports shared imports and constants from common)


def _squeeze(text: str) -> str:
    """Without spaces and slashes, in lower case: for comparing a quoted message with the one that was sent."""
    return re.sub(r"[\s/]+", "", text or "").lower()


class SelfRecallMixin:
    def _recallable(self, chat: ChatRef) -> list[dict]:
        """The character's replies sent within the last two minutes that are still recallable (oldest to newest), so earlier turns can also be recalled."""
        if not hasattr(self._transport, "recall"):
            return []
        now = self._clock.utcnow().timestamp()
        return [m for m in self._mine_recent.get(chat.key, []) if now - m["at"] <= RECALL_WINDOW_S]

    # ------------------------------------------------------------------ Recall eligibility
    def _note_seen(self, chat: ChatRef) -> None:
        """Mark all messages sent before a new incoming message as seen so they can no longer be recalled."""
        self._last_in[chat.key] = self._clock.utcnow().timestamp()

    def _recall_block(self, chat: ChatRef, entry: dict | None) -> str:
        """Return the reason a message cannot be recalled, or empty if allowed. Images are never recallable (sending images bypasses _remember_mine)."""
        if entry is None:
            return "not found (older than two minutes, a picture, or not the character's message)"
        if entry.get("image"):
            return "a picture, may not be taken back"
        if self._clock.utcnow().timestamp() - entry["at"] > RECALL_WINDOW_S:
            return "older than two minutes"
        if self._last_in.get(chat.key, -1.0) >= entry.get("since", entry["at"]):
            return "they have written since then (already seen), may not be taken back"
        return ""

    def _log_recall_wish(self, chat: ChatRef, target: str, where: str, entry: dict | None, incoming: str = "") -> None:
        """Log a recall attempt by the character (runtime log + recall_log)."""
        why = self._recall_block(chat, entry)
        log.info("Recall attempt chat=%s source=%s target=%s rule_check=%s", chat.key, where, target[:30], why or "allowed")
        turnlog.note("wants to take a message back" if self._cfg.self_recall == "on" else "wants to take a message back (off, only logged)", target=target, where=where,
                     verdict=why or "allowed")
        if not self._cfg.recall_log:
            return
        try:
            p = Path(self._cfg.recall_log)
            p.parent.mkdir(parents=True, exist_ok=True)
            row = {"at": f"{self._clock.now():%Y-%m-%d %H:%M:%S}", "chat": chat.key, "where": where, "target": target[:80],
                   "text": (entry or {}).get("text", "")[:120], "incoming": incoming[:120],
                   "verdict": why or "allowed", "mode": self._cfg.self_recall}
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            log.exception("Failed to write recall attempt log")

    def _find_mine(self, chat: ChatRef, target: str) -> dict | None:
        mine = self._recallable(chat)
        key = _squeeze(target)[:30]
        hit = [m for m in mine if key in _squeeze(m["text"])] if key else mine[-1:]
        return hit[-1] if hit else None

    def _drop_recalls(self, chat: ChatRef, text: str, where: str, incoming: str = "") -> str:
        """Strip any [[recall]] / [[recall: x]] markers anywhere in the text and log each occurrence."""
        if not RECALL_ANY.search(text or ""):
            return text
        for m in RECALL_ANY.finditer(text):
            target = (m.group(1) or "").strip(" “”\"'")
            if self._cfg.self_recall != "off":
                self._log_recall_wish(chat, target, where, self._find_mine(chat, target), incoming)
        return RECALL_ANY.sub("", text).strip()

    def _outgoing(self, chat: ChatRef, text: str) -> str:
        """Final pass: ensure outgoing text contains no internal [[command]] markers or bracketed pseudo-messages."""
        out = self._drop_recalls(chat, text, "before sending")
        if ANY_CMD.search(out):
            log.warning("Stripped leftover command before sending chat=%s: %s", chat.key, out[:80])
            out = ANY_CMD.sub("", out)
        return actions_mod.keep_own(out, False, body_too=False).strip()  # Whether action descriptions are allowed was already decided earlier

    def _remember_mine(self, chat: ChatRef, entry: dict) -> None:
        self._mine_recent[chat.key] = (self._recallable(chat) + [entry])[-5:]

    def _recall_note_v2(self, chat: ChatRef) -> str:
        """[Recallable]: list messages sent within the last two minutes that can still be recalled."""
        mine = [m for m in self._recallable(chat) if not self._recall_block(chat, m)] if self._cfg.self_recall == "on" else []
        if not mine:
            return ""
        now = self._clock.utcnow().timestamp()
        items = "; ".join(f"“{m['text'][:200]}” ({int(now - m['at'])} s ago)".replace("\n", " / ") for m in mine)
        return (f"[You can take it back] You sent these in the last two minutes and can still take them back: {items}. "
                "If one of them is wrong, contradicts something, went to the wrong person or should not have been said, take it back like people do: "
                "start your reply with [[recall: first words of that message]] and always follow it with the corrected message (a recall alone is ignored). "
                "Do not just say you take it back or that it does not count. If nothing is wrong, leave it; ordinary chat never needs this.")

    async def _recall_which(self, chat: ChatRef, target: str = "", where: str = "reply", incoming: str = "") -> bool:
        """Recall a message from the last two minutes matching target (prefix or substring; empty = latest).
        Returns False if not found, expired, or recall fails."""
        recall = getattr(self._transport, "recall", None)
        entry = self._find_mine(chat, target)
        if self._cfg.self_recall != "off":
            self._log_recall_wish(chat, target, where, entry, incoming)
        if self._cfg.self_recall != "on" or recall is None or entry is None or self._recall_block(chat, entry):
            return False
        ok = [await recall(chat, seq) for seq in entry["seqs"]]
        if not any(ok):
            turnlog.note("taking a message back failed", text=entry["text"])
            return False
        self._mine_recent[chat.key] = [m for m in self._mine_recent.get(chat.key, []) if m is not entry]
        if self._mine.get(chat.key, {}).get("pid") == entry["pid"]:
            self._mine.pop(chat.key, None)
        try:
            await self._messages.mark_recalled(chat, entry["pid"], RECALLED_TEXT)
        except Exception:
            log.exception("Failed to update history for recalled self message")
        log.info("Recalled own message chat=%s count=%d/%d", chat.key, sum(ok), len(ok))
        turnlog.note("took back a message", text=entry["text"])
        return True

    async def _look_back(self, chat: ChatRef, who: str, sent: str, history: list, incoming: str = "",
                         force: bool = False) -> dict | None:
        """Post-send check for hard factual errors in the just-sent message. Returns {kind, quote, against, correct}, or None if clean or on error."""
        if not force and not lookback_mod.worth(sent):
            return None
        task = "reply_review"
        if not self._router.has_route(task):
            return None
        p, now = self._prompts.persona, self._clock.now()
        owner = p.owner_title or "the owner"
        is_owner = self._prompts.is_owner(chat.platform, chat.chat_id)
        name = owner if is_owner else (who or "them")
        rows = [f"{h.created_at.astimezone(now.tzinfo):%m-%d %H:%M} {p.name if h.role == 'assistant' else name}: {h.text[:500]}"
                .replace("\n", " / ") for h in history[-12:] if h.text.strip()]
        if incoming:
            rows.append(f"{now:%m-%d %H:%M} {name}: {incoming[:360]}")
        talk = "\n".join(rows)
        try:
            r = await self._router.complete(task, [ChatMessage("user", lookback_mod.build_prompt(
                me=p.name, who=name, owner=owner, is_owner=is_owner, now=f"{now:%A %Y-%m-%d %H:%M}",
                material=self._life_note(sent), chat=talk, sent=sent))])
        except AllModelsFailed:
            return None
        return lookback_mod.parse(r.text, sent, talk)

    async def _look_back_after(self, chat: ChatRef, who: str, sent: str, history: list, incoming: str) -> None:
        """Run in the background without blocking chat. In log mode only record findings; in on mode actually recall and follow up with a correction unless the other person already replied."""
        mine = self._mine.get(chat.key)
        try:
            bad = await self._look_back(chat, who, sent, history, incoming)
        except Exception:
            log.exception("Post-send check failed (chat unaffected)")
            return
        if bad is None or mine is None:
            return
        log.info("Post-send check found error chat=%s %s: %s (conflicts with: %s)", chat.key, bad["kind"], bad["quote"], bad["against"][:40])
        target = _squeeze(mine["text"])[:30]
        if self._mine.get(chat.key) is not mine:  # Whether a new incoming message arrived is checked by _recall_block via _last_in
            self._log_recall_wish(chat, target, f"look back: {bad['kind']}", mine, incoming)
            return
        if not await self._recall_which(chat, target, f"look back: {bad['kind']}", incoming):
            return
        fixed = actions_mod.keep_own(polish(strip_commands(bad["correct"])), False)
        try:
            parts = await self._send_parts(chat, fixed)
        except TransportError:
            return
        if parts:
            await self._record(chat, parts, "lookback")

    async def on_recall(self, ev: MessageRecalled) -> None:
        """Handle an incoming recall: replace the entry in chat history with a recall placeholder, drop pending messages from the current turn, and restart if a reply is in progress."""
        self._recalled.add((ev.chat.key, ev.platform_msg_id))
        if len(self._recalled) > 500:
            self._recalled = set(list(self._recalled)[-300:])
        try:
            n = await self._messages.mark_recalled(ev.chat, ev.platform_msg_id, RECALLED_TEXT)
            log.info("Peer recalled message chat=%s seq=%s updated=%d", ev.chat.key, ev.platform_msg_id, n)
        except Exception:
            log.exception("Failed to update history for peer-recalled message")
        self._turns.changed[ev.chat.key].set()  # Wake up a turn waiting for the peer to finish so it re-evaluates
