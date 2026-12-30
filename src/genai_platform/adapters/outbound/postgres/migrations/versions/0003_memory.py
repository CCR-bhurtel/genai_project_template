"""Migration 0003_memory (SQL lives in genai_platform.adapters.outbound.postgres.schema)."""

from __future__ import annotations

from alembic import context, op

from genai_platform.adapters.outbound.postgres.schema import MIGRATIONS

revision = "0003_memory"
down_revision = "0002_platform"
branch_labels = None
depends_on = None
_M = MIGRATIONS[2]


def upgrade() -> None:
    op.execute(_M.upgrade % {"dims": context.config.attributes.get("dims", 256)})


def downgrade() -> None:
    op.execute(_M.downgrade)
