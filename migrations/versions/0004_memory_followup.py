"""Add memories.due_on and memories.followed (following up on dates)

Revision ID: 0004
Revises: 0003
"""
import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("memories") as batch:
        batch.add_column(sa.Column("due_on", sa.String(10), nullable=False, server_default=""))
        batch.add_column(sa.Column("followed", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    with op.batch_alter_table("memories") as batch:
        batch.drop_column("followed")
        batch.drop_column("due_on")
