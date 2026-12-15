"""add queue coordination columns

Revision ID: 4b6d0e52a91c
Revises: 9c1f4a7b2e08
Create Date: 2026-09-16

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "4b6d0e52a91c"
down_revision: str | None = "9c1f4a7b2e08"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # job_type is NOT NULL but pre-existing rows have no value, so it is backfilled
    # by a server default which is then dropped -- new inserts must be explicit.
    op.add_column("jobs", sa.Column("job_type", sa.Text(), nullable=False, server_default="echo"))
    op.alter_column("jobs", "job_type", server_default=None)

    op.add_column(
        "jobs", sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0"))
    )
    op.add_column("jobs", sa.Column("last_error", sa.Text(), nullable=True))
    op.add_column("jobs", sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("jobs", sa.Column("locked_by", sa.Text(), nullable=True))
    op.add_column("jobs", sa.Column("claim_token", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column(
        "jobs",
        sa.Column(
            "available_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.add_column("jobs", sa.Column("idempotency_key", sa.Text(), nullable=True))
    op.create_unique_constraint("uq_jobs_idempotency_key", "jobs", ["idempotency_key"])

    # The claim filters on status and available_at together. status is the leftmost
    # column of the new index, so status-only lookups are still covered and the
    # single-column index is redundant rather than complementary.
    op.create_index("ix_jobs_status_available_at", "jobs", ["status", "available_at"])
    op.drop_index("ix_jobs_status", table_name="jobs")


def downgrade() -> None:
    op.create_index("ix_jobs_status", "jobs", ["status"])
    op.drop_index("ix_jobs_status_available_at", table_name="jobs")
    op.drop_constraint("uq_jobs_idempotency_key", "jobs", type_="unique")
    for column in (
        "idempotency_key",
        "available_at",
        "claim_token",
        "locked_by",
        "locked_at",
        "last_error",
        "attempts",
        "job_type",
    ):
        op.drop_column("jobs", column)
