"""Alembic environment. The database address is passed in by aichar.storage.db.Database, not read from alembic.ini."""
from alembic import context
from sqlalchemy import create_engine, pool

from aichar.storage.models import Base

config = context.config
target_metadata = Base.metadata


def run_migrations_online() -> None:
    engine = create_engine(config.get_main_option("sqlalchemy.url"), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=connection.dialect.name == "sqlite",  # SQLite needs batch mode to alter tables
        )
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
