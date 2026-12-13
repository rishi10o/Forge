"""All SQL against the jobs table lives here.

Keeping it in one module is what makes the concurrency guarantees reviewable: every
statement that moves a job between states sits next to the others instead of being
scattered through route handlers and the worker loop.

Two rules hold throughout. Every state change is a single statement whose WHERE
clause asserts the state it expects to find, so a rowcount of 0 means someone else
got there first; there is never a read followed by a write. And every time value
comes from the database's now(), never from a worker, since the workers do not share
a clock.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, cast
from uuid import UUID

from sqlalchemy import (
    ColumnElement,
    CursorResult,
    Executable,
    Interval,
    Row,
    case,
    func,
    literal_column,
    select,
    update,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.orm import Session

from app.models import Job, JobStatus

# Renders as `interval '1 second'`, so `_ONE_SECOND * n` is a parameterised interval.
# Passing a timedelta through the driver would work too, but this keeps the arithmetic
# visible in the emitted SQL, which matters when reading an EXPLAIN.
_ONE_SECOND: ColumnElement[timedelta] = literal_column("interval '1 second'", type_=Interval())

_STATUS_TYPE = Job.__table__.c.status.type


def _status(value: JobStatus) -> ColumnElement[JobStatus]:
    """A status literal Postgres will accept inside a CASE.

    In `status = $1` the parameter type is inferred from the column, but a CASE
    resolves its own result type first and an untyped parameter there defaults to
    text, which will not assign to the enum column.
    """
    return sql_cast(value, _STATUS_TYPE)


def _rows_affected(db: Session, stmt: Executable) -> int:
    """Row count of a DML statement. The cast is needed because Result has no rowcount."""
    return cast("CursorResult[Any]", db.execute(stmt)).rowcount


@dataclass(frozen=True, slots=True)
class Claim:
    """Proof that this worker, and only this worker, owns the job right now.

    `token` is the fencing token. It must be presented to finish the job, which is
    what stops a worker whose lock already expired from writing a stale result.
    """

    job_id: UUID
    job_type: str
    payload: dict[str, Any]
    attempts: int
    token: UUID


@dataclass(frozen=True, slots=True)
class Written:
    """Confirmation that a guarded write matched its row.

    `age_seconds` is how long the job had existed when the write landed, measured by
    Postgres. Computing it in the worker instead would subtract a database timestamp
    from a worker clock, and the latency histogram would then carry whatever skew
    there is between the two.
    """

    age_seconds: float


# The database subtracts its own timestamps, so no worker clock enters the result.
_AGE_SECONDS = func.extract("epoch", func.now() - Job.created_at)

# Every write that ends a claim clears all three. Dropping the lock is the visible
# half; dropping the token is what makes a second write from the same worker a no-op.
_LOCK_CLEARED: dict[str, Any] = {"locked_at": None, "locked_by": None, "claim_token": None}


def _as_claim(row: Row[Any]) -> Claim:
    return Claim(
        job_id=row.id,
        job_type=row.job_type,
        payload=row.payload,
        attempts=row.attempts,
        token=row.claim_token,
    )


def _owned(job_id: UUID, token: UUID) -> tuple[ColumnElement[bool], ...]:
    """The fencing predicate, written once because all three parts carry weight.

    Without the token match, a worker whose lock expired can overwrite the result the
    new owner produced. Without the status match, a duplicate write can land on a job
    that has already settled. Having it in one place is the point: four copies of a
    three-part guard is four chances to omit a part.
    """
    return (
        Job.id == job_id,
        Job.claim_token == token,
        Job.status == JobStatus.processing,
    )


def _settle(db: Session, job_id: UUID, token: UUID, **values: Any) -> Written | None:
    """Applies a fenced outcome write. None means this worker no longer owned the row."""
    stmt = (
        update(Job)
        .where(*_owned(job_id, token))
        .values(**values, **_LOCK_CLEARED)
        .returning(_AGE_SECONDS.label("age_seconds"))
        .execution_options(synchronize_session=False)
    )
    row = db.execute(stmt).one_or_none()
    return None if row is None else Written(age_seconds=float(row.age_seconds))


def insert(
    db: Session,
    *,
    job_type: str,
    payload: dict[str, Any],
    idempotency_key: str | None = None,
) -> Job:
    """Stages a new pending job. The caller owns the commit."""
    job = Job(job_type=job_type, payload=payload, idempotency_key=idempotency_key)
    db.add(job)
    db.flush()
    return job


def get(db: Session, job_id: UUID) -> Job | None:
    return db.get(Job, job_id)


def find_by_idempotency_key(db: Session, key: str) -> Job | None:
    return db.execute(select(Job).where(Job.idempotency_key == key)).scalar_one_or_none()


def list_recent(db: Session, *, limit: int) -> Sequence[Job]:
    stmt = select(Job).order_by(Job.created_at.desc()).limit(limit)
    return db.execute(stmt).scalars().all()


def count_pending(db: Session) -> int:
    stmt = select(func.count()).select_from(Job).where(Job.status == JobStatus.pending)
    return db.execute(stmt).scalar_one()


_CLAIM_VALUES: dict[str, Any] = {
    "status": JobStatus.processing,
    "locked_at": func.now(),
    # Postgres generates the token, for the same reason it generates the timestamp:
    # it is the one participant every worker agrees with.
    "claim_token": func.gen_random_uuid(),
    # Counted at claim time. A worker that dies mid-job never reaches completion, so
    # a counter incremented there would stay at zero and the job would retry forever.
    "attempts": Job.attempts + 1,
}

_CLAIM_RETURNING = (Job.id, Job.job_type, Job.payload, Job.attempts, Job.claim_token)


def claim(db: Session, *, job_id: UUID, worker_id: str) -> Claim | None:
    """Claims one known job. Returns None if another worker already has it.

    The WHERE clause is the entire mutual exclusion mechanism. Postgres applies the
    row lock for the UPDATE itself, so of two workers racing on the same id exactly
    one finds the row still `pending` and the other matches nothing.
    """
    stmt = (
        update(Job)
        .where(
            Job.id == job_id,
            Job.status == JobStatus.pending,
            Job.available_at <= func.now(),
        )
        .values(**_CLAIM_VALUES, locked_by=worker_id)
        .returning(*_CLAIM_RETURNING)
        .execution_options(synchronize_session=False)
    )
    row = db.execute(stmt).one_or_none()
    return None if row is None else _as_claim(row)


def claim_next(
    db: Session,
    *,
    worker_id: str,
    limit: int,
    job_type: str | None = None,
) -> list[Claim]:
    """Claims up to `limit` claimable jobs without being handed their ids.

    Used by the recovery paths and by the batcher, which needs several jobs of one
    type at once. The inner SELECT takes row locks with SKIP LOCKED so a worker walks
    past rows another worker is already claiming instead of queueing behind them --
    plain FOR UPDATE would serialise the whole pool on the oldest pending row.

    Nesting the SELECT inside the UPDATE keeps it to one statement, so there is no
    window between choosing the rows and owning them.

    The inner ORDER BY decides which rows are taken, not the order they come back
    in: RETURNING emits rows in whatever order the UPDATE touched them.
    """
    candidates = (
        select(Job.id)
        .where(Job.status == JobStatus.pending, Job.available_at <= func.now())
        .order_by(Job.created_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    if job_type is not None:
        candidates = candidates.where(Job.job_type == job_type)

    stmt = (
        update(Job)
        .where(Job.id.in_(candidates.scalar_subquery()))
        .values(**_CLAIM_VALUES, locked_by=worker_id)
        .returning(*_CLAIM_RETURNING)
        .execution_options(synchronize_session=False)
    )
    return [_as_claim(row) for row in db.execute(stmt).all()]


def complete(db: Session, *, job_id: UUID, token: UUID, result: dict[str, Any]) -> Written | None:
    """Records success. None means the write was fenced off and must be discarded.

    Matching on the token is what makes that possible: if the lock expired and the
    reaper handed the job to another worker, this worker's token no longer matches
    any row and it cannot overwrite the result the new owner produced.
    """
    return _settle(db, job_id, token, status=JobStatus.done, result=result, last_error=None)


def release_for_retry(
    db: Session,
    *,
    job_id: UUID,
    token: UUID,
    error: str,
    delay_seconds: float,
) -> Written | None:
    """Returns the job to pending, unclaimable until the backoff elapses.

    The delay is a duration computed by the worker; the instant it is measured from
    is the database's now(). Storing a deadline rather than sleeping is what makes
    the backoff hold across the whole pool instead of only in this process.
    """
    return _settle(
        db,
        job_id,
        token,
        status=JobStatus.pending,
        available_at=func.now() + _ONE_SECOND * delay_seconds,
        last_error=error,
    )


def dead_letter(db: Session, *, job_id: UUID, token: UUID, error: str) -> Written | None:
    """Parks a job that has exhausted its attempts, so nothing retries it again."""
    return _settle(db, job_id, token, status=JobStatus.failed, last_error=error)


def release(db: Session, *, job_id: UUID, token: UUID) -> bool:
    """Hands an untouched job straight back, with no attempt charged.

    Used on graceful shutdown: the worker is stopping by request, not failing, so
    burning one of the job's retries would punish a deploy.
    """
    stmt = (
        update(Job)
        .where(*_owned(job_id, token))
        .values(
            status=JobStatus.pending,
            available_at=func.now(),
            attempts=Job.attempts - 1,
            **_LOCK_CLEARED,
        )
        .execution_options(synchronize_session=False)
    )
    return _rows_affected(db, stmt) == 1


@dataclass(frozen=True, slots=True)
class ReapOutcome:
    requeued: tuple[UUID, ...]
    dead_lettered: tuple[UUID, ...]


def reap_expired_locks(
    db: Session,
    *,
    timeout_seconds: float,
    max_attempts: int,
    limit: int,
) -> ReapOutcome:
    """Recovers jobs held by workers that are no longer running.

    A crashed worker leaves its job `processing` forever, because the only process
    that would have finished it is gone. The lock timestamp is the liveness proxy: if
    it has not moved within the visibility timeout, the owner is presumed dead.

    Jobs that have already used all their attempts are dead-lettered instead of being
    re-driven. Without that branch a job that kills its worker every time (by running
    out of memory, say) would be recovered forever and never fail.

    Clearing claim_token is the other half of the fencing guard: the moment the lock
    is revoked, the old owner's completion no longer matches any row.
    """
    exhausted = Job.attempts >= max_attempts

    candidates = (
        select(Job.id)
        .where(
            Job.status == JobStatus.processing,
            Job.locked_at < func.now() - _ONE_SECOND * timeout_seconds,
        )
        .order_by(Job.locked_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )

    stmt = (
        update(Job)
        .where(Job.id.in_(candidates.scalar_subquery()))
        .values(
            status=case(
                (exhausted, _status(JobStatus.failed)),
                else_=_status(JobStatus.pending),
            ),
            last_error=case(
                (exhausted, "lock expired after final attempt; worker presumed lost"),
                else_=Job.last_error,
            ),
            available_at=func.now(),
            **_LOCK_CLEARED,
        )
        .returning(Job.id, Job.status)
        .execution_options(synchronize_session=False)
    )
    rows = db.execute(stmt).all()
    return ReapOutcome(
        requeued=tuple(row.id for row in rows if row.status == JobStatus.pending),
        dead_lettered=tuple(row.id for row in rows if row.status == JobStatus.failed),
    )


def stale_pending_ids(db: Session, *, older_than_seconds: float, limit: int) -> Sequence[UUID]:
    """Claimable jobs that nothing appears to be coming for.

    Covers a signal lost because a worker popped an id and died before claiming it.
    Retries are not this query's job: the failure write refreshes updated_at, and
    this threshold is longer than a short backoff, so a retry would wait out the
    threshold instead of the delay it was given. See due_retry_ids.

    Read-only on purpose: the caller just pushes these ids back onto the queue.
    Re-signalling an id that is already queued is harmless: the duplicate pop finds
    the job no longer pending and discards it, because the claim is the only
    authority. Under a sustained backlog that does mean some redundant signals, which
    is why the threshold should sit above the normal queue wait.
    """
    stmt = (
        select(Job.id)
        .where(
            Job.status == JobStatus.pending,
            Job.available_at <= func.now(),
            Job.updated_at < func.now() - _ONE_SECOND * older_than_seconds,
        )
        .order_by(Job.created_at)
        .limit(limit)
    )
    return db.execute(stmt).scalars().all()


def due_retry_ids(db: Session, *, limit: int) -> Sequence[UUID]:
    """Retries whose backoff has elapsed and which have not been published since.

    `available_at > updated_at` holds only when the last write scheduled a future
    time. A fresh insert sets the two equal, and a reaped row sets both to now(),
    so neither is selected here. The sweep bumps updated_at after it publishes the
    id, which is what stops the same retry matching on every pass.
    """
    stmt = (
        select(Job.id)
        .where(
            Job.status == JobStatus.pending,
            Job.available_at <= func.now(),
            Job.available_at > Job.updated_at,
        )
        .order_by(Job.available_at)
        .limit(limit)
    )
    return db.execute(stmt).scalars().all()


def mark_signalled(db: Session, job_ids: Sequence[UUID]) -> None:
    """Drops published retries out of due_retry_ids without touching settled rows.

    updated_at on a finished job is the completion time the benchmark reads. A sweep
    that rewrote it would move that timestamp to whenever the sweep happened to run.
    """
    if not job_ids:
        return
    stmt = (
        update(Job)
        .where(Job.id.in_(job_ids), Job.status == JobStatus.pending)
        .values(updated_at=func.now())
        .execution_options(synchronize_session=False)
    )
    db.execute(stmt)
