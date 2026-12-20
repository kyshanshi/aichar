"""Database connections and schema migrations."""
from __future__ import annotations

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"


def _sync_url(url: str) -> str:
    """Strip async driver suffix so Alembic migrations run with a sync driver."""
    u = make_url(url)
    return u.set(drivername=u.drivername.split("+")[0]).render_as_string(hide_password=False)


class Database:
    def __init__(self, url: str) -> None:
        self.url = url
        u = make_url(url)
        self.is_sqlite = u.get_backend_name() == "sqlite"
        if self.is_sqlite and u.database and u.database != ":memory:":
            Path(u.database).parent.mkdir(parents=True, exist_ok=True)
        self.engine: AsyncEngine = create_async_engine(url)
        if self.is_sqlite:
            # Enable WAL mode for concurrent reads/writes and better crash resilience
            @event.listens_for(self.engine.sync_engine, "connect")
            def _pragmas(dbapi_conn, _record):  # noqa: ANN001
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA busy_timeout=5000")
                cur.close()

        self.session: async_sessionmaker[AsyncSession] = async_sessionmaker(self.engine, expire_on_commit=False)

    def _alembic_config(self) -> Config:
        cfg = Config()
        cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
        cfg.set_main_option("sqlalchemy.url", _sync_url(self.url).replace("%", "%%"))
        return cfg

    async def migrate(self) -> None:
        """Upgrade the database schema to the latest revision. Called at startup; no-op if already current."""
        await asyncio.to_thread(command.upgrade, self._alembic_config(), "head")

    async def close(self) -> None:
        await self.engine.dispose()
