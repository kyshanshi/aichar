"""Catch-up and public utility mixin: startup offline backfill, missed replies, and friend list.

Inherited by ConversationService."""
from __future__ import annotations

from .common import *  # noqa: F401,F403 (re-exports shared imports and constants from common)


SAY_QUEUE_KEY = "conversation.say_queue"


class CatchUpMixin:
    async def say_queued(self) -> int:
        """Send follow-up messages queued by the owner or external scripts in the state store.
        Runs after connecting and backfilling, using the proactive speech pipeline so the character reads chat history and phrases each message itself. Clears the queue before sending and does not retry failures. Returns the count actually sent."""
        if self._state is None:
            return 0
        items = await self._state.get(SAY_QUEUE_KEY, []) or []
        if not items:
            return 0
        await self._state.set(SAY_QUEUE_KEY, [], self._clock.now())
        done = 0
        for it in items:
            try:
                platform, chat_type, chat_id = str(it["chat"]).split(":", 2)
                said = await self._speak(ChatRef(platform, chat_type, chat_id), str(it.get("who") or ""),
                                         str(it["instruction"]))
            except Exception:
                log.exception("Failed to send queued follow-up message item=%s", it)
                continue
            log.info("Queued follow-up message chat=%s sent=%s", it.get("chat"), said[:60].replace("\n", " / "))
            done += bool(said)
        return done

    async def friend_ids(self) -> list[str]:
        get = getattr(self._transport, "friend_ids", None)
        return await get() if get is not None else []

    async def backfill(self) -> int:
        """After connecting, backfill messages received while the core was offline from the platform into chat history.
        Covers only direct-chat friends and watched group chats within the last BACKFILL_HOURS, newer than the latest stored message per chat, skipping duplicates.
        Backfilled direct chats are later evaluated by catch_up; group messages are stored as context only. Returns the number of added messages."""
        fetch = getattr(self._transport, "fetch_history", None)
        if fetch is None or self._backfilled:
            return 0
        self._backfilled = True
        platform = next(iter(self._prompts.owner_ids), "console")
        chats = [ChatRef(platform, "private", f) for f in await self.friend_ids()]
        chats += [ChatRef(platform, "group", g) for g, perm in self._cfg.groups.items() if perm.watch]
        cutoff = self._clock.utcnow() - timedelta(hours=BACKFILL_HOURS)
        added = 0
        for chat in chats:
            try:
                latest = await self._messages.recent(chat, 1)
                since = max(cutoff, latest[-1].created_at) if latest else cutoff
                for m in await fetch(chat.chat_type, chat.chat_id, 30):
                    if m.sent_at <= since or await self._messages.exists(chat, m.platform_msg_id):
                        continue
                    if chat.chat_type == "private" and not m.sender_is_friend:
                        continue
                    await self._messages.add(chat, role="user", sender_id=m.sender_id, sender_name=m.sender_name,
                                             text=m.text, segments=m.segments, platform_msg_id=m.platform_msg_id,
                                             created_at=m.sent_at)
                    added += 1
            except Exception:
                log.exception("Offline message backfill failed chat=%s", chat.key)
            await self._clock.sleep(0.2)
        log.info("Offline message backfill: checked %d chats, added %d messages", len(chats), added)
        return added

    async def reply_missed(self, rows: list[dict], note: str) -> bool:
        """Catch up on messages received while asleep after waking up; skip chats that have had new activity since."""
        if not rows or self._turns.closed:
            return False
        msgs = [TurnBuffer.decode_row(r) for r in rows]
        chat = msgs[-1].chat
        if self._turns.busy(chat.key) or self.mode_for(msgs[-1]) == "ignore":
            return False
        latest = await self._messages.recent(chat, 1)
        if latest and latest[-1].id > int(rows[-1]["stored_id"]):
            return False
        new_trace()
        msg = dataclasses.replace(
            msgs[-1], segments=(Segment.text("\n".join(m.text for m in msgs)),), mentioned_me=True)
        history = await self._messages.recent_before(chat, int(rows[0]["stored_id"]), self._cfg.history_turns)
        # Also detect work tasks (drawing, files) during catch-up so requests are actually executed instead of only promised
        work = await self._work_note(msg, history, False)
        try:
            return bool(await self._reply(msg, history, Advice(situation="\n".join(x for x in (note, work) if x))))
        except TransportError:
            return False

    async def catch_up(self) -> int:
        """Check unanswered direct-chat messages, decide whether to reply, and send replies where needed. Returns the number of chats replied to.

        Designed to be retry-safe if the network is still down after waking up.
        Finds direct chats where the last message is from the other party, within 14 hours, and idle for over 2 minutes (not currently being handled), limited to chats the character has previously replied in (ignoring strangers and friend requests). Records the processed watermark once replied or intentionally skipped; leaves it unset if the model is unreachable so the next run retries."""
        if self._turns.closed or self._state is None:
            return 0
        # Avoid repeatedly regenerating the same reply during a prolonged transport outage
        # Skip while disconnected; catch up normally once reconnected
        if not getattr(self, "transport_online", True):
            log.info("Catch-up skipped: transport is offline")
            return 0
        now = self._clock.utcnow()
        done = 0
        for chat, last_id, last_at in await self._messages.active_chats(now - timedelta(seconds=CATCHUP_MAX_AGE_S)):
            if chat.chat_type != "private" or self._turns.busy(chat.key):
                continue
            key = f"conversation.caught_up:{chat.key}"
            if int(await self._state.get(key, 0) or 0) >= last_id:
                continue
            recent = await self._messages.recent(chat, 30)
            if not any(m.role == "assistant" for m in recent):
                continue  # Ignore chats the character has never replied in (strangers, friend requests)
            trailing: list = []
            for m in reversed(recent):
                if m.role == "assistant":
                    break
                trailing.append(m)
            trailing.reverse()
            trailing = [m for m in trailing if m.text.strip()]
            if not trailing or (now - trailing[-1].created_at).total_seconds() < CATCHUP_MIN_AGE_S:
                continue
            last = trailing[-1]
            msg = InboundMessage(chat, last.sender_id, last.sender_name, (Segment.text("\n".join(m.text for m in trailing)),),
                                 True, f"catchup-{last.id}", last.created_at)
            if self.mode_for(msg) == "ignore":
                await self._state.set(key, last_id, self._clock.now())
                continue
            ago = int((now - trailing[0].created_at).total_seconds() // 60)
            when = f"{ago} minutes ago" if ago < 60 else f"over {ago // 60} h ago"
            history = await self._messages.recent_before(chat, trailing[0].id, self._cfg.history_turns)
            new_trace()
            self._gen_failed = False
            # Check for work task requests (drawing, files) in caught-up messages
            # Run work task detection here too so the character does not just agree verbally without acting
            work = await self._work_note(msg, history, False)
            situation = "\n".join(x for x in (CATCHUP_NOTE.format(when=when), work) if x)
            try:
                ok = await self._reply(msg, history, Advice(situation=situation))
            except TransportError:
                continue  # Delivery failed: retry on the next pass
            if self._gen_failed:
                log.warning("Catch-up failed: model unreachable, will retry chat=%s", chat.key)
                continue
            await self._state.set(key, last_id, self._clock.now())
            log.info("Catch-up processed chat=%s count=%d replied=%s", chat.key, len(trailing), bool(ok))
            done += bool(ok)
        return done
