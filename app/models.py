import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Index, Integer, Text, func, text
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class JobStatus(enum.StrEnum):
    pending = "pending"
    processing = "processing"
    done = "done"
    failed = "failed"


class Job(Base):
    """A unit of work and its position in the state machine.

    pending -> processing -> done
                         \\-> pending (retry, after available_at)
                         \\-> failed  (dead letter, attempts exhausted)

    This row is the source of truth. Redis carries nothing but a copy of the id as
    a wake-up signal, so the queue can be rebuilt from this table at any time.
    """

    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_type: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[JobStatus] = mapped_column(
        SAEnum(JobStatus), nullable=False, default=JobStatus.pending
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    # Incremented when the job is claimed, not when it completes: a worker that dies
    # mid-job never reaches completion, and a counter it never touched would let the
    # job retry forever.
    attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    locked_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Fencing token, reissued on every claim. A worker whose lock has expired may
    # still be alive and finish late; requiring a matching token on completion means
    # its write affects zero rows instead of overwriting the legitimate result.
    claim_token: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)

    # Backoff is a timestamp, not a sleep: a retried job has to be unclaimable by
    # every worker until its delay elapses, which no single process can enforce.
    available_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # Unique but nullable: Postgres allows repeated NULLs in a unique index, so
    # callers that supply no key simply opt out of deduplication.
    idempotency_key: Mapped[str | None] = mapped_column(Text, nullable=True, unique=True)

    # Timestamps come from the database clock, never the app's. Lock expiry is a
    # comparison against now(), and with several worker processes there is no single
    # app clock, since skew between them must not be able to expire a healthy lock.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        # Covers the claim scan's filter (status, available_at). It replaces the
        # standalone status index rather than joining it: status is the leftmost
        # column, so status-only lookups still use this one.
        Index("ix_jobs_status_available_at", "status", "available_at"),
        # claim_next stops after a few rows ordered by created_at. Once most of the
        # table is completed work, a partial index is the one that stays small
        # enough to walk in that order.
        Index(
            "ix_jobs_pending_created_at",
            "created_at",
            postgresql_where=text("status = 'pending'::jobstatus"),
        ),
        # Same shape for the reaper, which orders expired locks by locked_at.
        Index(
            "ix_jobs_processing_locked_at",
            "locked_at",
            postgresql_where=text("status = 'processing'::jobstatus"),
        ),
    )
