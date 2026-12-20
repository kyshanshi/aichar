from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import inspect

from aichar.core.events import ChatRef, Segment
from aichar.storage import Database, LLMCallRepo, MessageRepo, StateRepo
from aichar.storage.models import Base

CHAT = ChatRef("console", "private", "1001")
T0 = datetime(2026, 11, 15, 21, 0, tzinfo=ZoneInfo("America/New_York"))


async def test_migration_matches_models(db: Database):
    """The tables built by the migrations must match the definitions in models.py (tables, columns, nullability, indexes)."""

    def snapshot(conn):
        insp = inspect(conn)
        out = {}
        for t in insp.get_table_names():
            if t == "alembic_version":
                continue
            out[t] = {
                "cols": {c["name"]: bool(c["nullable"]) for c in insp.get_columns(t)},
                "idx": {i["name"]: tuple(i["column_names"]) for i in insp.get_indexes(t)},
            }
        return out

    async with db.engine.connect() as conn:
        migrated = await conn.run_sync(snapshot)

    expected = {
        t.name: {
            "cols": {c.name: bool(c.nullable) for c in t.columns},
            "idx": {i.name: tuple(c.name for c in i.columns) for i in t.indexes},
        }
        for t in Base.metadata.sorted_tables
    }
    assert migrated == expected


async def test_migrate_is_idempotent(db: Database):
    await db.migrate()
    await db.migrate()


async def test_messages_roundtrip_order_and_isolation(db: Database):
    repo = MessageRepo(db)
    other = ChatRef("console", "group", "1001")  # the same number, but a group: must not be mixed up
    for i in range(5):
        await repo.add(
            CHAT, role="user", sender_id="1001", sender_name="Robin", text=f"m{i}",
            segments=(Segment.text(f"m{i}"),), platform_msg_id=str(i), created_at=T0 + timedelta(seconds=i),
        )
    await repo.add(
        other, role="user", sender_id="1", sender_name="x", text="another chat",
        segments=(), platform_msg_id="99", created_at=T0,
    )
    got = await repo.recent(CHAT, 3)
    assert [m.text for m in got] == ["m2", "m3", "m4"]  # the last 3, oldest first
    assert got[0].created_at.tzinfo == timezone.utc
    assert got[0].created_at == (T0 + timedelta(seconds=2))  # the same moment after converting the time zone
    assert await repo.exists(CHAT, "3") and not await repo.exists(CHAT, "99")
    assert not await repo.exists(CHAT, "")


async def test_naive_datetime_is_rejected(db: Database):
    with pytest.raises(Exception, match="need a time zone"):
        await MessageRepo(db).add(
            CHAT, role="user", sender_id="1", sender_name="", text="x", segments=(),
            platform_msg_id="1", created_at=datetime(2026, 1, 1),
        )


async def test_data_survives_reopen(tmp_path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'p.db').as_posix()}"
    d1 = Database(url)
    await d1.migrate()
    await MessageRepo(d1).add(
        CHAT, role="user", sender_id="1001", sender_name="Robin", text="remember me",
        segments=(Segment.text("remember me"),), platform_msg_id="1", created_at=T0,
    )
    await d1.close()

    d2 = Database(url)
    await d2.migrate()  # migrating again after a restart must not destroy data
    assert [m.text for m in await MessageRepo(d2).recent(CHAT, 10)] == ["remember me"]
    await d2.close()


async def test_llm_usage_summary(db: Database):
    repo = LLMCallRepo(db)
    base = dict(task="chat_reply", provider="p", model="m", latency_ms=10, error="")
    await repo.add(ok=True, prompt_tokens=100, completion_tokens=20, cost=0.5, created_at=T0, **base)
    await repo.add(ok=False, prompt_tokens=0, completion_tokens=0, cost=0.0, created_at=T0 + timedelta(hours=1), **base)
    s = await repo.summary()
    assert (s.calls, s.failed, s.prompt_tokens, s.completion_tokens, s.cost) == (2, 1, 100, 20, 0.5)
    assert (await repo.summary(since=T0 + timedelta(minutes=30))).calls == 1
    assert (await LLMCallRepo(db).summary(since=T0 + timedelta(days=1))).calls == 0


async def test_state_repo(db: Database):
    repo = StateRepo(db)
    assert await repo.get("k", default={"a": 1}) == {"a": 1}
    await repo.set("k", {"mood": 0.3}, T0)
    await repo.set("k", {"mood": 0.5}, T0)
    assert await repo.get("k") == {"mood": 0.5}
