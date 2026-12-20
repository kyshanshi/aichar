"""Table memory_vectors: embeddings for finding memories by meaning

Revision ID: 0005
Revises: 0004
"""
import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "memory_vectors",
        sa.Column("memory_id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("text_hash", sa.String(40), nullable=False),
        sa.Column("vec", sa.LargeBinary(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("memory_vectors")
