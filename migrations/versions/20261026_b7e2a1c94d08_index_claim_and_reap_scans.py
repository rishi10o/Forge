"""index the claim and reap scans

Revision ID: b7e2a1c94d08
Revises: 4b6d0e52a91c
Create Date: 2026-10-26

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b7e2a1c94d08"
down_revision: str | None = "4b6d0e52a91c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Partial, because completed rows are the bulk of the table and neither scan
    # reads them. The claim walks pending rows in created_at order and stops; the
    # reaper walks processing rows in locked_at order. The cast is required: a bare
    # string literal is text, and text does not compare with the status enum.
    op.create_index(
        "ix_jobs_pending_created_at",
        "jobs",
        ["created_at"],
        postgresql_where=sa.text("status = 'pending'::jobstatus"),
    )
    op.create_index(
        "ix_jobs_processing_locked_at",
        "jobs",
        ["locked_at"],
        postgresql_where=sa.text("status = 'processing'::jobstatus"),
    )


def downgrade() -> None:
    op.drop_index("ix_jobs_processing_locked_at", table_name="jobs")
    op.drop_index("ix_jobs_pending_created_at", table_name="jobs")
