"""Storage for work tasks. See models.WorkTask."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import func, select

from .db import Database
from .models import WorkTask

ACCEPTED = ("queued", "running", "done")  # Statuses that count toward quota: accepted tasks (excluding dropped or failed ones)
OPEN = ("asking", "queued", "running")


@dataclass(slots=True)
class Task:
    id: int
    platform: str
    chat_type: str
    chat_id: str
    requester_id: str
    requester_name: str
    tier: str
    kind: str
    title: str
    brief: str
    status: str
    step: str
    attempts: int
    workdir: str
    output: str
    files: list[str] = field(default_factory=list)
    error: str = ""
    fatigue_done: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def chat_key(self) -> str:
        return f"{self.platform}:{self.chat_type}:{self.chat_id}"


def _task(r: WorkTask) -> Task:
    return Task(r.id, r.platform, r.chat_type, r.chat_id, r.requester_id, r.requester_name, r.tier, r.kind, r.title,
                r.brief, r.status, r.step, r.attempts, r.workdir, r.output, json.loads(r.files_json or "[]"), r.error,
                r.fatigue_done, r.created_at, r.updated_at)


class WorkRepo:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def add(self, *, platform: str, chat_type: str, chat_id: str, requester_id: str, requester_name: str,
                  tier: str, kind: str, title: str, brief: str, status: str, files: list[str], now: datetime) -> int:
        row = WorkTask(platform=platform, chat_type=chat_type, chat_id=chat_id, requester_id=requester_id,
                       requester_name=requester_name, tier=tier, kind=kind, title=title[:128], brief=brief,
                       status=status, step="", attempts=0, workdir="", output="",
                       files_json=json.dumps(files, ensure_ascii=False), error="", fatigue_done=False,
                       created_at=now, updated_at=now)
        async with self._db.session() as s, s.begin():
            s.add(row)
            await s.flush()
            return row.id

    async def get(self, task_id: int) -> Task | None:
        async with self._db.session() as s:
            r = await s.get(WorkTask, task_id)
            return _task(r) if r else None

    async def update(self, task_id: int, now: datetime, **fields) -> None:
        if "files" in fields:
            fields["files_json"] = json.dumps(fields.pop("files"), ensure_ascii=False)
        async with self._db.session() as s, s.begin():
            r = await s.get(WorkTask, task_id)
            if r is None:
                return
            for k, v in fields.items():
                setattr(r, k, v)
            r.updated_at = now

    async def by_status(self, *statuses: str) -> list[Task]:
        stmt = select(WorkTask).where(WorkTask.status.in_(statuses)).order_by(WorkTask.id)
        async with self._db.session() as s:
            return [_task(r) for r in (await s.execute(stmt)).scalars()]

    async def open_in_chat(self, platform: str, chat_type: str, chat_id: str, requester_id: str) -> list[Task]:
        """Open work tasks for this user in this chat (clarifying, queued, or running), newest first."""
        stmt = (select(WorkTask)
                .where(WorkTask.platform == platform, WorkTask.chat_type == chat_type, WorkTask.chat_id == chat_id,
                       WorkTask.requester_id == requester_id, WorkTask.status.in_(OPEN))
                .order_by(WorkTask.id.desc()))
        async with self._db.session() as s:
            return [_task(r) for r in (await s.execute(stmt)).scalars()]

    async def last_done(self, platform: str, chat_type: str, chat_id: str, requester_id: str,
                        since: datetime) -> Task | None:
        """Most recently delivered work task for this user in this chat since the given time."""
        stmt = (select(WorkTask)
                .where(WorkTask.platform == platform, WorkTask.chat_type == chat_type, WorkTask.chat_id == chat_id,
                       WorkTask.requester_id == requester_id, WorkTask.status == "done",
                       WorkTask.updated_at >= since)
                .order_by(WorkTask.id.desc()).limit(1))
        async with self._db.session() as s:
            r = (await s.execute(stmt)).scalars().first()
            return _task(r) if r else None

    async def drawn(self, platform: str, chat_id: str = "", limit: int = 8) -> list[Task]:
        """Completed and sent drawings, newest first. Empty chat_id matches all recipients; resends of earlier images are excluded."""
        stmt = select(WorkTask).where(WorkTask.platform == platform, WorkTask.kind == "image", WorkTask.status == "done",
                                      WorkTask.output != "", WorkTask.tier != "again")
        if chat_id:
            stmt = stmt.where(WorkTask.chat_id == chat_id)
        async with self._db.session() as s:
            return [_task(r) for r in (await s.execute(stmt.order_by(WorkTask.id.desc()).limit(limit))).scalars()]

    async def used(self, requester_id: str, tier: str, since: datetime) -> int:
        """Number of accepted tasks at this tier for this user since the given time (for quota checks)."""
        stmt = select(func.count()).where(WorkTask.requester_id == requester_id, WorkTask.tier == tier,
                                          WorkTask.status.in_(ACCEPTED), WorkTask.created_at >= since)
        async with self._db.session() as s:
            return int((await s.execute(stmt)).scalar() or 0)

    async def count_kind(self, kind: str, since: datetime, exclude: list[str] | tuple = ()) -> int:
        """Total accepted tasks of this kind across all users since the given time, excluding proactive drawings (tier=share)
        and users listed in exclude."""
        stmt = select(func.count()).where(WorkTask.kind == kind, WorkTask.status.in_(ACCEPTED),
                                          WorkTask.created_at >= since, WorkTask.tier.not_in(("share", "again")))
        if exclude:
            stmt = stmt.where(WorkTask.requester_id.not_in(list(exclude)))
        async with self._db.session() as s:
            return int((await s.execute(stmt)).scalar() or 0)

    async def count_tier(self, tier: str, since: datetime) -> int:
        """Total tasks at this tier since the given time (used for the daily proactive share drawing limit)."""
        stmt = select(func.count()).where(WorkTask.tier == tier, WorkTask.created_at >= since)
        async with self._db.session() as s:
            return int((await s.execute(stmt)).scalar() or 0)
