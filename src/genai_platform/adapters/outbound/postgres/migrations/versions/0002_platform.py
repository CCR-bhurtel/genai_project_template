"""Migration 0002_platform (SQL lives in genai_platform.adapters.outbound.postgres.schema)."""

from __future__ import annotations

from alembic import context, op

from genai_platform.adapters.outbound.postgres.schema import MIGRATIONS

revision = "0002_platform"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None
_M = MIGRATIONS[1]


def upgrade() -> None:
    op.execute(_M.upgrade % {"dims": context.config.attributes.get("dims", 256)})


def downgrade() -> None:
    op.execute(_M.downgrade)
