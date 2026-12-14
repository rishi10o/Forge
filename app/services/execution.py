"""Running a claimed job and recording what happened.

The handler runs outside a transaction. The claim is committed before the work
starts and the outcome is written in a second one, because holding a transaction
open across the handler would keep a row lock and an idle-in-transaction connection
for the whole duration of a job measured in seconds, blocking vacuum and tying up a
connection from a small pool.

Every write is fenced. Between the claim and the outcome the lock may have expired
and the job may have been handed to another worker, so each write asserts the claim
token and a write matching no row is dropped rather than retried.
"""

import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.orm import Session

from app import backoff, handlers, metrics
from app.config import settings
from app.db import session_scope
from app.handlers import HandlerRequest, JobResult, PermanentError
from app.models import JobStatus
from app.repositories import jobs as jobs_repo
from app.repositories.jobs import Claim, Written

logger = logging.getLogger(__name__)

SessionFactory = Callable[[], AbstractContextManager[Session]]

# Result bodies are stored in the job row, so a handler returning something huge
# would bloat the table and every subsequent read of it.
MAX_ERROR_CHARS = 2000


@dataclass(frozen=True, slots=True)
class Settled:
    job_id: UUID
    status: JobStatus
    attempts: int
    # True when the write matched no row: this worker no longer owned the job. The
    # work was still done, which is the cost of at-least-once delivery, but the
    # result is discarded because a live owner's result outranks it.
    fenced: bool
    error: str | None = None


def execute(claims: Sequence[Claim], *, sessions: SessionFactory = session_scope) -> list[Settled]:
    """Runs one batch of same-type claims and records each job's outcome.

    A batch is normally one job. When the serving layer groups several, a handler
    failure fails all of them, since the failure belongs to the call rather than to
    any one input. Each still gets its own retry decision, and because the backoff is
    jittered they come back spread across different batches, so a single poison input
    eventually ends up alone and dead-letters without taking the others with it.
    """
    if not claims:
        return []

    job_type = claims[0].job_type
    requests = [HandlerRequest(job_id=claim.job_id, payload=claim.payload) for claim in claims]
    metrics.batch_size.labels(job_type).observe(len(claims))

    try:
        spec = handlers.get(job_type)
        # Timed even when it raises: failures are usually the slow ones, so dropping
        # them would bias the histogram towards the fast path.
        with metrics.timed(metrics.job_duration, job_type):
            results = spec.run(requests)
        if len(results) != len(requests):
            raise PermanentError(
                f"handler {job_type!r} returned {len(results)} results for {len(requests)} jobs"
            )
    except PermanentError as exc:
        return _record_failures(claims, exc, retryable=False, sessions=sessions)
    except Exception as exc:
        # Includes bugs in the handler, not just expected failures. A crash is still
        # a failed attempt, and swallowing it here would leave the job `processing`
        # until the reaper noticed, which is slower and loses the error text.
        logger.exception("handler %r raised on a batch of %d", job_type, len(claims))
        return _record_failures(claims, exc, retryable=True, sessions=sessions)

    return _record_successes(claims, results, sessions=sessions)


def _record_successes(
    claims: Sequence[Claim],
    results: Sequence[JobResult],
    *,
    sessions: SessionFactory,
) -> list[Settled]:
    outcomes: list[tuple[Claim, Written | None]] = []
    with sessions() as db:
        for claim, result in zip(claims, results, strict=True):
            written = jobs_repo.complete(db, job_id=claim.job_id, token=claim.token, result=result)
            outcomes.append((claim, written))
        db.commit()
    # Counted after the commit. A rollback would otherwise report work the database
    # does not contain, and the dashboard would drift from the table it describes.
    return [_record(claim, written, status=JobStatus.done) for claim, written in outcomes]


def _record_failures(
    claims: Sequence[Claim],
    exc: BaseException,
    *,
    retryable: bool,
    sessions: SessionFactory,
) -> list[Settled]:
    message = _describe(exc)
    outcomes: list[tuple[Claim, Written | None, JobStatus]] = []
    with sessions() as db:
        for claim in claims:
            outcomes.append(_settle_failure(db, claim, message=message, retryable=retryable))
        db.commit()
    return [
        _record(claim, written, status=status, error=message) for claim, written, status in outcomes
    ]


def _settle_failure(
    db: Session, claim: Claim, *, message: str, retryable: bool
) -> tuple[Claim, Written | None, JobStatus]:
    exhausted = claim.attempts >= settings.MAX_ATTEMPTS
    if not retryable or exhausted:
        written = jobs_repo.dead_letter(db, job_id=claim.job_id, token=claim.token, error=message)
        return claim, written, JobStatus.failed

    delay = backoff.delay_seconds(claim.attempts)
    written = jobs_repo.release_for_retry(
        db,
        job_id=claim.job_id,
        token=claim.token,
        error=message,
        delay_seconds=delay,
    )
    return claim, written, JobStatus.pending


def _record(
    claim: Claim,
    written: Written | None,
    *,
    status: JobStatus,
    error: str | None = None,
) -> Settled:
    """Turns the outcome of a guarded write into a Settled, and counts it."""
    if written is None:
        logger.warning(
            "discarding outcome for job %s: claim token no longer owns the row "
            "(lock expired and the job was re-driven)",
            claim.job_id,
        )
        metrics.jobs_fenced.labels(claim.job_type).inc()
    else:
        metrics.jobs_settled.labels(claim.job_type, status).inc()
        if status is not JobStatus.pending:
            # Only terminal transitions: a retry's age is not the job's end-to-end
            # latency, and counting it would pull the histogram towards the failures.
            metrics.job_latency.labels(claim.job_type).observe(written.age_seconds)

    return Settled(
        job_id=claim.job_id,
        status=status,
        attempts=claim.attempts,
        fenced=written is None,
        error=error,
    )


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]


def claim_one(
    job_id: UUID,
    *,
    worker_id: str,
    sessions: SessionFactory = session_scope,
) -> Claim | None:
    """Claims one signalled job, committing before returning it.

    Committing is what publishes the lock. Until then the row lock belongs to an
    open transaction, so no other worker can see that the job is taken, and the
    handler is about to run for however long it takes.
    """
    with sessions() as db:
        claim = jobs_repo.claim(db, job_id=job_id, worker_id=worker_id)
        db.commit()
    return claim


def claim_batch(
    *,
    worker_id: str,
    limit: int,
    job_type: str | None = None,
    sessions: SessionFactory = session_scope,
) -> list[Claim]:
    with sessions() as db:
        claims = jobs_repo.claim_next(db, worker_id=worker_id, limit=limit, job_type=job_type)
        db.commit()
    return claims


def release(claim: Claim, *, sessions: SessionFactory = session_scope) -> bool:
    """Hands a claimed but unstarted job back without charging an attempt.

    Called when a worker is asked to stop before it began the work. The job did not
    fail, so spending one of its retries on a deploy would be wrong.
    """
    with sessions() as db:
        released = jobs_repo.release(db, job_id=claim.job_id, token=claim.token)
        db.commit()
    return released
