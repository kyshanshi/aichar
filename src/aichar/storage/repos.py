"""Repository layer: all other modules read and write the database through here instead of raw SQL."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import case, func, select

from aichar.core.events import ChatRef, InboundMessage, Segment

from .db import Database
from .models import LLMCall, Memory, MemoryVector, Message, StateEntry


@dataclass(frozen=True, slots=True)
class StoredMessage:
    role: str  # user / assistant
    sender_id: str
    sender_name: str
    text: str
    created_at: datetime
    id: int = 0


@dataclass(frozen=True, slots=True)
class PrivateContactSummary:
    """Aggregated contact-activity facts without identities or direct chat content."""

    people: int
    messages: int
    latest_at: datetime | None


@dataclass(frozen=True, slots=True)
class PrivateThread:
    """Summary of a person's direct chat activity with the character over a time window."""

    chat_id: str
    name: str
    messages: int  # Number of messages sent by the peer
    first_at: datetime
    last_at: datetime
    last_id: int
    snippets: tuple[str, ...]  # Recent messages from the peer, oldest first
    replied: bool  # Whether the character replied during this window
    # Conversation bursts split by idle gap as (start, end, peer_msg_count), oldest first
    # Splitting bursts prevents the model from merging today's chat into last night's time range
    sessions: tuple[tuple[datetime, datetime, int], ...] = ()


SESSION_GAP_S = 2 * 3600  # Gap threshold separating consecutive conversation bursts


def _utc(dt):
    """Ensure timestamps returned by aggregate queries carry UTC tzinfo."""
    from datetime import timezone

    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt
CLAIM_KINDS = ("claim", "claim_ok", "claim_no")  # Third-party claim status: unverified / confirmed by owner / rejected by owner


class MessageRepo:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def private_threads(
        self, platform: str, exclude_id: str, since: datetime, until: datetime, snippets: int = 3, limit: int = 400,
    ) -> list[PrivateThread]:
        """Direct chats active in this window excluding exclude_id, ordered newest first. Reads persisted records only."""
        stmt = (
            select(Message)
            .where(Message.platform == platform, Message.chat_type == "private", Message.chat_id != exclude_id,
                   Message.created_at >= since, Message.created_at <= until)
            .order_by(Message.id.desc()).limit(limit)
        )
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        by_chat: dict[str, list[Message]] = {}
        for r in reversed(rows):
            by_chat.setdefault(r.chat_id, []).append(r)
        out = []
        for chat_id, ms in by_chat.items():
            users = [m for m in ms if m.role == "user"]
            if not users:
                continue
            sessions: list[list] = []
            for m in ms:
                if sessions and (m.created_at - sessions[-1][1]).total_seconds() < SESSION_GAP_S:
                    sessions[-1][1] = m.created_at
                else:
                    sessions.append([m.created_at, m.created_at, 0])
                if m.role == "user":
                    sessions[-1][2] += 1
            out.append(PrivateThread(
                chat_id, users[-1].sender_name, len(users), users[0].created_at, users[-1].created_at, ms[-1].id,
                tuple(m.text for m in users[-snippets:] if m.text.strip()), any(m.role == "assistant" for m in ms),
                tuple((a, b, n) for a, b, n in sessions if n),
            ))
        return sorted(out, key=lambda t: t.last_id, reverse=True)

    async def update_text(self, message_id: int, text: str) -> None:
        """Update the text of a stored message."""
        async with self._db.session() as s, s.begin():
            row = await s.get(Message, message_id)
            if row is not None:
                row.text = text

    async def names_by_sender(self) -> dict[str, list[str]]:
        """Display names used by each account (direct chat remarks, group nicknames, etc.), most frequent first."""
        from sqlalchemy import func
        stmt = (select(Message.sender_id, Message.sender_name, func.count())
                .where(Message.role == "user", Message.sender_name != "")
                .group_by(Message.sender_id, Message.sender_name))
        out: dict[str, list[tuple[int, str]]] = {}
        async with self._db.session() as s:
            for sid, name, n in (await s.execute(stmt)).all():
                out.setdefault(sid, []).append((n, name))
        return {sid: [name for _, name in sorted(v, reverse=True)] for sid, v in out.items()}

    async def own_since(self, since: datetime, limit: int = 30) -> list[StoredMessage]:
        """Messages sent by the character across all chats in this window, oldest first, for consistency checks."""
        stmt = (select(Message).where(Message.role == "assistant", Message.created_at >= since)
                .order_by(Message.id.desc()).limit(limit))
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return [StoredMessage(r.role, r.sender_id, r.sender_name, r.text, r.created_at, r.id) for r in reversed(rows)]

    async def chats_since(
        self, platform: str, since: datetime, *, sender_id: str = "", role: str = "", chat_type: str = "",
    ) -> list[tuple[ChatRef, datetime]]:
        """Chats where a given sender or role posted after since: (chat_id, last_msg_time), newest first."""
        stmt = select(Message.chat_type, Message.chat_id, func.max(Message.created_at)).where(
            Message.platform == platform, Message.created_at >= since)
        if sender_id:
            stmt = stmt.where(Message.sender_id == sender_id, Message.role == "user")
        if role:
            stmt = stmt.where(Message.role == role)
        if chat_type:
            stmt = stmt.where(Message.chat_type == chat_type)
        stmt = stmt.group_by(Message.chat_type, Message.chat_id)
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).all()
        out = [(ChatRef(platform, t, c), _utc(at)) for t, c, at in rows]
        return sorted(out, key=lambda x: x[1], reverse=True)

    async def active_chats(self, since: datetime) -> list[tuple[ChatRef, int, datetime]]:
        """Chats with activity after since: (chat_id, last_msg_id, last_msg_time)."""
        stmt = (
            select(Message.platform, Message.chat_type, Message.chat_id, func.max(Message.id), func.max(Message.created_at))
            .where(Message.created_at >= since)
            .group_by(Message.platform, Message.chat_type, Message.chat_id)
        )
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).all()
        return [(ChatRef(p, t, c), int(i), at) for p, t, c, i, at in rows]

    async def add(
        self,
        chat: ChatRef,
        *,
        role: str,
        sender_id: str,
        sender_name: str,
        text: str,
        segments: tuple[Segment, ...] | list[Segment],
        platform_msg_id: str,
        created_at: datetime,
    ) -> int:
        row = Message(
            platform=chat.platform,
            chat_type=chat.chat_type,
            chat_id=chat.chat_id,
            role=role,
            sender_id=sender_id,
            sender_name=sender_name,
            text=text,
            segments_json=json.dumps([asdict(s) for s in segments], ensure_ascii=False),
            platform_msg_id=platform_msg_id,
            created_at=created_at,
        )
        async with self._db.session() as s, s.begin():
            s.add(row)
        return row.id

    async def add_inbound_pending(
        self, msg: InboundMessage, *, state_key: str, previous_rows: list[dict],
        due: float | None, received_at: float, now: datetime,
    ) -> int:
        """Persist the inbound message and pending reply entry in one transaction so dedup cannot succeed without queuing recovery.

        Caller holds the chat lock; previous_rows is the persisted snapshot of unconsumed queue items.
        Does not mutate the input list; caller updates the in-memory queue only after commit."""
        row = Message(
            platform=msg.chat.platform, chat_type=msg.chat.chat_type, chat_id=msg.chat.chat_id,
            role="user", sender_id=msg.sender_id, sender_name=msg.sender_name, text=msg.text,
            segments_json=json.dumps([asdict(s) for s in msg.segments], ensure_ascii=False),
            platform_msg_id=msg.platform_msg_id, created_at=msg.sent_at,
        )
        message = asdict(msg)
        message["sent_at"] = msg.sent_at.isoformat()
        async with self._db.session() as s, s.begin():
            s.add(row)
            await s.flush()
            rows = [*previous_rows, {"message": message, "stored_id": row.id, "received_at": received_at}]
            payload = json.dumps({"rows": rows, "due": due}, ensure_ascii=False)
            pending = await s.get(StateEntry, state_key)
            if pending is None:
                s.add(StateEntry(key=state_key, value_json=payload, updated_at=now))
            else:
                pending.value_json = payload
                pending.updated_at = now
        return row.id

    async def recent(self, chat: ChatRef, limit: int) -> list[StoredMessage]:
        """Return the latest limit messages in this chat, ordered oldest first."""
        stmt = (
            select(Message)
            .where(Message.platform == chat.platform, Message.chat_type == chat.chat_type, Message.chat_id == chat.chat_id)
            # Order by insertion ID rather than timestamp: inbound timestamps come from the platform server while replies use local time
            # Clock skew between server and host would scramble question/reply ordering if sorted by timestamp
            .order_by(Message.id.desc())
            .limit(limit)
        )
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return [StoredMessage(r.role, r.sender_id, r.sender_name, r.text, r.created_at, r.id) for r in reversed(rows)]

    async def before(self, chat: ChatRef, before_id: int, limit: int) -> list[StoredMessage]:
        """Return the last limit messages in this chat with id < before_id, oldest first (strictly by id, unlike recent_before)."""
        stmt = (
            select(Message)
            .where(Message.platform == chat.platform, Message.chat_type == chat.chat_type,
                   Message.chat_id == chat.chat_id, Message.id < before_id)
            .order_by(Message.id.desc())
            .limit(limit)
        )
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return [StoredMessage(r.role, r.sender_id, r.sender_name, r.text, r.created_at, r.id) for r in reversed(rows)]

    async def recent_before(self, chat: ChatRef, before_id: int, limit: int) -> list[StoredMessage]:
        """Exclude this batch and later inbound messages while keeping replies already completed before this query.

        New inbound messages may be saved while the prior reply is still generating, giving that reply a larger id;
        filtering strictly by id < before_id would drop it. The chat worker serializes replies."""
        stmt = (
            select(Message)
            .where(Message.platform == chat.platform, Message.chat_type == chat.chat_type,
                     Message.chat_id == chat.chat_id, (Message.id < before_id) | (Message.role == "assistant"))
            .order_by(Message.id.desc())
            .limit(limit)
        )
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return [StoredMessage(r.role, r.sender_id, r.sender_name, r.text, r.created_at, r.id) for r in reversed(rows)]

    async def recent_private_contacts(
        self, platform: str, owner_id: str, since: datetime, until: datetime,
    ) -> PrivateContactSummary:
        """Inbound direct-chat counts from other users on this platform, limited to saved records within the given closed range.

        Does not read names, body text, or segments; excludes group chats, outbound messages, the owner, and future records.
        An empty result only means nothing was found in saved records, not that no contact occurred outside them."""
        stmt = select(
            func.count(func.distinct(Message.sender_id)), func.count(), func.max(Message.created_at),
        ).where(
            Message.platform == platform,
            Message.chat_type == "private",
            Message.role == "user",
            Message.sender_id.not_in((owner_id, "self", "")),
            Message.chat_id != owner_id,
            Message.created_at >= since,
            Message.created_at <= until,
        )
        async with self._db.session() as s:
            people, messages, latest = (await s.execute(stmt)).one()
        return PrivateContactSummary(int(people), int(messages), latest)

    async def since(self, chat: ChatRef, after_id: int, limit: int) -> list[StoredMessage]:
        """Messages in this chat with id > after_id, oldest first, up to limit."""
        stmt = (
            select(Message)
            .where(Message.platform == chat.platform, Message.chat_type == chat.chat_type,
                   Message.chat_id == chat.chat_id, Message.id > after_id)
            .order_by(Message.id)
            .limit(limit)
        )
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return [StoredMessage(r.role, r.sender_id, r.sender_name, r.text, r.created_at, r.id) for r in rows]

    async def id_range(self, first_id: int, last_id: int, limit: int = 80, chat: ChatRef | None = None) -> list[StoredMessage]:
        """Messages with id in [first_id, last_id], oldest first; filtered to chat if provided. Used to fetch original quotes for memories."""
        stmt = select(Message).where(Message.id >= first_id, Message.id <= last_id)
        if chat is not None:
            stmt = stmt.where(Message.platform == chat.platform, Message.chat_type == chat.chat_type,
                              Message.chat_id == chat.chat_id)
        stmt = stmt.order_by(Message.id).limit(limit)
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return [StoredMessage(r.role, r.sender_id, r.sender_name, r.text, r.created_at, r.id) for r in rows]

    async def mark_recalled(self, chat: ChatRef, platform_msg_id: str, text: str) -> int:
        """Replace a peer-recalled message in chat history with a recall notice. Returns the number of updated rows."""
        if not platform_msg_id:
            return 0
        stmt = select(Message).where(Message.platform == chat.platform, Message.chat_type == chat.chat_type,
                                     Message.chat_id == chat.chat_id, Message.platform_msg_id == platform_msg_id)
        async with self._db.session() as s, s.begin():
            rows = (await s.execute(stmt)).scalars().all()
            for r in rows:
                r.text = text
                r.segments_json = json.dumps([{"type": "text", "data": {"text": text}}], ensure_ascii=False)
        return len(rows)

    async def count_since(self, chat: ChatRef, after_id: int) -> int:
        stmt = select(func.count()).where(
            Message.platform == chat.platform, Message.chat_type == chat.chat_type,
            Message.chat_id == chat.chat_id, Message.id > after_id,
        )
        async with self._db.session() as s:
            return int((await s.execute(stmt)).scalar_one())

    async def exists(self, chat: ChatRef, platform_msg_id: str) -> bool:
        """Whether this inbound message was already processed (the transport may redeliver messages after reconnecting)."""
        if not platform_msg_id:
            return False
        stmt = select(func.count()).where(
            Message.platform == chat.platform,
            Message.chat_type == chat.chat_type,
            Message.chat_id == chat.chat_id,
            Message.role == "user",
            Message.platform_msg_id == platform_msg_id,
        )
        async with self._db.session() as s:
            return (await s.execute(stmt)).scalar_one() > 0


@dataclass(frozen=True, slots=True)
class UsageSummary:
    calls: int
    failed: int
    prompt_tokens: int
    completion_tokens: int
    cost: float


class LLMCallRepo:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def add(
        self,
        *,
        task: str,
        provider: str,
        model: str,
        ok: bool,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        latency_ms: int,
        error: str,
        created_at: datetime,
        cached_tokens: int = 0,
    ) -> None:
        async with self._db.session() as s, s.begin():
            s.add(
                LLMCall(
                    task=task,
                    provider=provider,
                    model=model,
                    ok=ok,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                    cost=cost,
                    latency_ms=latency_ms,
                    error=error[:500],
                    created_at=created_at,
                )
            )

    async def summary(self, since: datetime | None = None) -> UsageSummary:
        stmt = select(
            func.count(),
            func.coalesce(func.sum(case((LLMCall.ok.is_(False), 1), else_=0)), 0),
            func.coalesce(func.sum(LLMCall.prompt_tokens), 0),
            func.coalesce(func.sum(LLMCall.completion_tokens), 0),
            func.coalesce(func.sum(LLMCall.cost), 0.0),
        )
        if since is not None:
            stmt = stmt.where(LLMCall.created_at >= since)
        async with self._db.session() as s:
            calls, failed, pt, ct, cost = (await s.execute(stmt)).one()
        return UsageSummary(int(calls), int(failed), int(pt), int(ct), float(cost))


class StateRepo:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def get(self, key: str, default: Any = None) -> Any:
        async with self._db.session() as s:
            row = await s.get(StateEntry, key)
        return default if row is None else json.loads(row.value_json)

    async def set(self, key: str, value: Any, now: datetime) -> None:
        async with self._db.session() as s, s.begin():
            row = await s.get(StateEntry, key)
            payload = json.dumps(value, ensure_ascii=False)
            if row is None:
                s.add(StateEntry(key=key, value_json=payload, updated_at=now))
            else:
                row.value_json = payload
                row.updated_at = now

    async def list_prefix(self, prefix: str) -> dict[str, Any]:
        """Read persisted state for the given namespace; prefix is matched literally without SQL wildcards."""
        stmt = select(StateEntry).where(StateEntry.key.startswith(prefix, autoescape=True)).order_by(StateEntry.key)
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return {row.key: json.loads(row.value_json) for row in rows}


@dataclass(frozen=True, slots=True)
class MemoryItem:
    id: int
    kind: str
    text: str
    importance: float
    scope: str
    subject_id: str
    subject_name: str
    created_at: datetime
    recall_count: int
    active: bool
    keywords: str = ""
    source_to_id: int = 0  # Last supporting message (messages.id)
    source_from_id: int = 0  # First supporting message
    due_on: str = ""  # Date the event occurs (YYYY-MM-DD) for casual follow-up when the day arrives
    followed: bool = False


# Memory kinds excluded from general recall, each handled separately (summaries, impressions, daily recaps)
SPECIAL_KINDS = ("episode", "impression", "day", "thread", "diary")  # thread: latest status tracked per topic


def _item(r: Memory) -> MemoryItem:
    return MemoryItem(r.id, r.kind, r.text, r.importance, r.scope, r.subject_id, r.subject_name,
                      r.created_at, r.recall_count, r.active, r.keywords or "", r.source_to_id or 0,
                      r.source_from_id or 0, r.due_on or "", bool(r.followed))


class MemoryRepo:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def add(
        self, *, kind: str, text: str, importance: float, scope: str, subject_id: str, subject_name: str,
        source_from_id: int, source_to_id: int, created_at: datetime, keywords: str = "", due_on: str = "",
    ) -> int:
        row = Memory(kind=kind, text=text, importance=importance, scope=scope, subject_id=subject_id,
                     subject_name=subject_name, source_from_id=source_from_id, source_to_id=source_to_id,
                     created_at=created_at, recall_count=0, active=True, keywords=keywords, due_on=due_on,
                     followed=False)
        async with self._db.session() as s, s.begin():
            s.add(row)
        return row.id

    async def candidates(
        self, scope: str, *, group_subject_id: str = "", all_groups: bool = False, everywhere: bool = False,
        limit: int = 2000,
    ) -> list[MemoryItem]:
        """Memories eligible for recall in the current chat.

        - Always includes memories from the current chat (scope).
        - group_subject_id: also includes things this person said publicly in group chats.
        - all_groups: also includes memories from all group chats (public spaces).
        Memories from other people's direct chats are never included."""
        is_group = Memory.scope.like("%:group:%")
        cond = Memory.scope == scope
        if all_groups:
            # Owner: group-chat memories plus claims from others awaiting verification or already verified by the owner
            cond = cond | is_group | Memory.kind.in_(CLAIM_KINDS)
        elif group_subject_id:
            cond = cond | (is_group & (Memory.subject_id == group_subject_id))
        if everywhere:  # No chat scoping (the owner disabled privacy boundaries)
            cond = Memory.scope != "self"  # Self-facts are fetched separately via self_facts; avoid duplicates here
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.kind.not_in(SPECIAL_KINDS), cond)
                .order_by(Memory.id.desc()).limit(limit))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def episodes(self, scopes: list[str], since: datetime | None = None, limit: int = 50,
                       exclude: bool = False, kind: str = "episode") -> list[MemoryItem]:
        """Conversation summaries for these chats, newest first (or all other chats when exclude=True).
        kind="thread": latest per-topic status (also scoped by chat)."""
        if not scopes and not exclude:
            return []
        in_scope = Memory.scope.not_in(scopes) if exclude else Memory.scope.in_(scopes)
        stmt = select(Memory).where(Memory.active.is_(True), Memory.kind == kind, in_scope)
        if since is not None:
            stmt = stmt.where(Memory.created_at >= since)
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt.order_by(Memory.id.desc()).limit(limit))).scalars().all()]

    async def in_scope(self, scope: str, kinds: tuple[str, ...], limit: int = 300) -> list[MemoryItem]:
        """Active memories of the specified kinds recorded in this chat, newest first."""
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.scope == scope, Memory.kind.in_(kinds))
                .order_by(Memory.id.desc()).limit(limit))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def self_facts(self, limit: int = 300) -> list[MemoryItem]:
        """Facts the character has stated about itself (kind="self"), newest first. Recallable in any chat."""
        stmt = select(Memory).where(Memory.active.is_(True), Memory.kind == "self").order_by(Memory.id.desc()).limit(limit)
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def due_between(self, first: str, last: str) -> list[MemoryItem]:
        """Unfollowed-up events with due dates in [first, last] (YYYY-MM-DD)."""
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.followed.is_(False), Memory.due_on != "",
                                     Memory.due_on >= first, Memory.due_on <= last)
                .order_by(Memory.due_on.desc(), Memory.importance.desc()))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def mark_followed(self, memory_id: int) -> None:
        async with self._db.session() as s, s.begin():
            row = await s.get(Memory, memory_id)
            if row is not None:
                row.followed = True

    async def single(self, kind: str, scope: str) -> MemoryItem | None:
        """Singleton memory per chat (or per day), such as person impressions or daily recaps."""
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.kind == kind, Memory.scope == scope)
                .order_by(Memory.id.desc()).limit(1))
        async with self._db.session() as s:
            r = (await s.execute(stmt)).scalars().first()
        return _item(r) if r is not None else None

    async def put_single(self, *, kind: str, scope: str, text: str, subject_id: str, subject_name: str,
                         created_at: datetime, keywords: str = "") -> int:
        """Insert or update a singleton memory in place rather than creating a new row."""
        async with self._db.session() as s, s.begin():
            row = (await s.execute(select(Memory).where(Memory.active.is_(True), Memory.kind == kind,
                                                        Memory.scope == scope).limit(1))).scalars().first()
            if row is None:
                row = Memory(kind=kind, text=text, importance=0.6, scope=scope, subject_id=subject_id,
                             subject_name=subject_name, source_from_id=0, source_to_id=0, created_at=created_at,
                             recall_count=0, active=True, keywords=keywords, due_on="", followed=False)
                s.add(row)
            else:
                row.text, row.created_at, row.subject_name, row.keywords = text, created_at, subject_name, keywords
        return row.id

    async def between(self, kinds: tuple[str, ...], since: datetime, until: datetime, limit: int = 40) -> list[MemoryItem]:
        """Memories of the specified kinds recorded within this time window, oldest first."""
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.kind.in_(kinds), Memory.created_at >= since,
                                     Memory.created_at < until).order_by(Memory.created_at).limit(limit))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def about(self, subject_id: str, scope: str, limit: int = 15) -> list[MemoryItem]:
        """Memories about a specific person (excluding special kinds like summaries), newest first."""
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.kind.not_in(SPECIAL_KINDS),
                                     (Memory.subject_id == subject_id) | (Memory.scope == scope))
                .order_by(Memory.id.desc()).limit(limit))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def vectors(self, ids: list[int], model: str) -> dict[int, tuple[str, list[float]]]:
        """Precomputed embeddings for these memories: {id: (text_hash, vector)}."""
        if not ids:
            return {}
        from array import array

        stmt = select(MemoryVector).where(MemoryVector.memory_id.in_(ids), MemoryVector.model == model)
        async with self._db.session() as s:
            rows = (await s.execute(stmt)).scalars().all()
        return {r.memory_id: (r.text_hash, array("f", r.vec).tolist()) for r in rows}

    async def save_vectors(self, items: dict[int, tuple[str, list[float]]], model: str) -> None:
        """Insert or overwrite embeddings: {id: (text_hash, vector)}."""
        if not items:
            return
        from array import array

        async with self._db.session() as s, s.begin():
            for mid, (h, vec) in items.items():
                row = await s.get(MemoryVector, mid)
                blob = array("f", vec).tobytes()
                if row is None:
                    s.add(MemoryVector(memory_id=mid, model=model, text_hash=h, vec=blob))
                else:
                    row.model, row.text_hash, row.vec = model, h, blob

    async def claims_in(self, scopes: list[str], limit: int = 20) -> list[MemoryItem]:
        """Claims made by others in these chats (both unverified and owner-verified), newest first."""
        if not scopes:
            return []
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.kind.in_(CLAIM_KINDS), Memory.scope.in_(scopes))
                .order_by(Memory.id.desc()).limit(limit))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def pending_claims(self, since: datetime, limit: int = 20) -> list[MemoryItem]:
        """Unverified claims from others not yet checked with the owner (kind="claim"), ordered by importance."""
        stmt = (select(Memory).where(Memory.active.is_(True), Memory.kind == "claim", Memory.created_at >= since)
                .order_by(Memory.importance.desc(), Memory.id.desc()).limit(limit))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def resolve_claim(self, memory_id: int, is_true: bool, note: str) -> bool:
        """Record the owner's verdict: promote the claim to a verified memory with the owner's note appended."""
        async with self._db.session() as s, s.begin():
            row = await s.get(Memory, memory_id)
            if row is None or row.kind != "claim":
                return False
            # Keep it tagged as a peer claim so it still surfaces when chatting with them, now with its verdict
            row.kind = "claim_ok" if is_true else "claim_no"
            row.text = f"{row.text} ({note})"
            if not is_true:
                row.importance = max(row.importance, 0.7)  # Keep high importance for debunked claims
            return True

    async def refresh(self, memory_id: int, *, importance: float, created_at: datetime | None, source_to_id: int,
                      due_on: str = "") -> None:
        """Refresh an already-known memory by updating its timestamp and importance without inserting a duplicate. Preserves created_at when None.
        due_on: backfill the due date if supplied now and previously unset."""
        async with self._db.session() as s, s.begin():
            row = await s.get(Memory, memory_id)
            if row is not None:
                row.importance = max(row.importance, importance)
                if created_at is not None:
                    row.created_at = created_at
                if due_on and not row.due_on:
                    row.due_on = due_on
                row.source_to_id = source_to_id

    async def rewrite(self, memory_id: int, *, text: str, keywords: str, created_at: datetime,
                      source_to_id: int) -> None:
        """Overwrite a memory's text (used to replace a topic thread with merged latest status)."""
        async with self._db.session() as s, s.begin():
            row = await s.get(Memory, memory_id)
            if row is not None:
                row.text, row.keywords = text, keywords
                row.created_at, row.source_to_id = created_at, source_to_id

    async def mark_recalled(self, ids: list[int]) -> None:
        if not ids:
            return
        async with self._db.session() as s, s.begin():
            for r in (await s.execute(select(Memory).where(Memory.id.in_(ids)))).scalars():
                r.recall_count += 1

    async def list_all(self, include_inactive: bool = False) -> list[MemoryItem]:
        stmt = select(Memory).order_by(Memory.id)
        if not include_inactive:
            stmt = stmt.where(Memory.active.is_(True))
        async with self._db.session() as s:
            return [_item(r) for r in (await s.execute(stmt)).scalars().all()]

    async def set_active(self, memory_id: int, active: bool) -> bool:
        async with self._db.session() as s, s.begin():
            row = await s.get(Memory, memory_id)
            if row is None:
                return False
            row.active = active
            return True
