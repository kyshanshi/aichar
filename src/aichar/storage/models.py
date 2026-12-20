"""Database schema definitions (SQLAlchemy 2.0).

Uses portable column types so SQLite can later migrate to PostgreSQL.
Any schema change must include a matching Alembic migration under migrations/versions/;
tests/test_storage.py verifies that migrated tables match these models."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, LargeBinary, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator):
    """Store and load datetimes in UTC, restoring UTC tzinfo on read since SQLite drops timezone metadata."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("datetimes written to the database need a time zone")
        return value.astimezone(timezone.utc)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    pass


class Message(Base):
    """Chat messages received and sent by the character."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32))
    chat_type: Mapped[str] = mapped_column(String(16))  # private / group
    chat_id: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(16))  # user / assistant
    sender_id: Mapped[str] = mapped_column(String(64))
    sender_name: Mapped[str] = mapped_column(String(128), default="")
    text: Mapped[str] = mapped_column(Text)
    segments_json: Mapped[str] = mapped_column(Text, default="[]")
    platform_msg_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime())

    __table_args__ = (Index("ix_messages_chat_time", "platform", "chat_type", "chat_id", "created_at"),)


class LLMCall(Base):
    """Record of each model call for token and cost accounting; omits prompt and response bodies."""

    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task: Mapped[str] = mapped_column(String(64))
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    ok: Mapped[bool] = mapped_column(Boolean)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cached_tokens: Mapped[int] = mapped_column(Integer, default=0)  # Portion of prompt tokens served from cache
    cost: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime())

    __table_args__ = (Index("ix_llm_calls_time", "created_at"),)


class Memory(Base):
    """Long-term memory: a single-sentence note consolidated from actual chat history, with no speculation."""

    __tablename__ = "memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(16))  # fact = stable fact/preference/agreement about someone; event = something that happened
    text: Mapped[str] = mapped_column(Text)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    scope: Mapped[str] = mapped_column(String(128))  # Source chat ID for this memory, e.g., console:private:123
    subject_id: Mapped[str] = mapped_column(String(64), default="")  # Platform account ID this memory is about, or empty if unknown
    subject_name: Mapped[str] = mapped_column(String(128), default="")
    source_from_id: Mapped[int] = mapped_column(Integer, default=0)  # Supporting message ID range (messages.id)
    source_to_id: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime())  # Timestamp of the event (taken from the last message in the batch)
    recall_count: Mapped[int] = mapped_column(Integer, default=0)
    keywords: Mapped[str] = mapped_column(Text, default="")  # Space-separated retrieval synonyms generated during consolidation
    active: Mapped[bool] = mapped_column(Boolean, default=True)  # False = manually deactivated so it is no longer recalled (row kept)
    # Scheduled date (YYYY-MM-DD, or empty) for casual follow-up when due
    due_on: Mapped[str] = mapped_column(String(10), default="")
    followed: Mapped[bool] = mapped_column(Boolean, default=False)  # Whether the character has already followed up (or hit the reminder limit)

    __table_args__ = (Index("ix_memories_scope", "scope", "active"),)


class MemoryVector(Base):
    """Cached embedding vector for semantic memory search; recomputed when text_hash changes."""

    __tablename__ = "memory_vectors"

    memory_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model: Mapped[str] = mapped_column(String(64))
    text_hash: Mapped[str] = mapped_column(String(40))
    vec: Mapped[bytes] = mapped_column(LargeBinary)  # Serialized float32 array


class WorkTask(Base):
    """Work tasks the character agreed to do for someone.

    Persisted for crash recovery: each completed step is recorded so restarts resume cleanly
    without repeating model calls or resending files.
    status: asking (confirming tier) / queued (waiting for a free slot) / running / done /
            failed / dropped (abandoned after staying busy).
    step (progress while running): written / rendered / sent."""

    __tablename__ = "work_tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32))
    chat_type: Mapped[str] = mapped_column(String(16))
    chat_id: Mapped[str] = mapped_column(String(64))
    requester_id: Mapped[str] = mapped_column(String(64))
    requester_name: Mapped[str] = mapped_column(String(128), default="")
    tier: Mapped[str] = mapped_column(String(16))  # normal tier / full tier / unsure (not yet confirmed)
    kind: Mapped[str] = mapped_column(String(16))  # ppt / doc
    title: Mapped[str] = mapped_column(String(128), default="")
    brief: Mapped[str] = mapped_column(Text, default="")  # Task brief (user request summarized by the model)
    status: Mapped[str] = mapped_column(String(16))
    step: Mapped[str] = mapped_column(String(16), default="")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    workdir: Mapped[str] = mapped_column(String(512), default="")
    output: Mapped[str] = mapped_column(String(512), default="")  # Path to the generated output file
    files_json: Mapped[str] = mapped_column(Text, default="[]")  # Input files sent by the requester (workspace paths)
    error: Mapped[str] = mapped_column(Text, default="")
    fatigue_done: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime())
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime())

    __table_args__ = (Index("ix_work_status", "status"), Index("ix_work_requester", "requester_id", "created_at"))


class StateEntry(Base):
    """Key-value state table storing current state and last_simulated_at for emotion and life simulation modules."""

    __tablename__ = "state"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime())
