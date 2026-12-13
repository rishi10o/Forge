"""Accepting work from clients.

The ordering here is the durability rule: the job is committed to Postgres before it
is signalled or acknowledged. Nothing is promised to a client that could be lost.
A signal that fails after that commit is a delay, recovered by the sweep, not a
reason to tell the client the submission failed: the client would retry it, and
without an idempotency key that retry is a second job.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import handlers, metrics
from app.config import settings
from app.models import Job
from app.queue import JobQueue
from app.repositories import jobs as jobs_repo
from app.schemas import JobCreate

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Accepted:
    job: Job
    # True when an idempotency key matched an earlier submission, so this request
    # queued no new work. Lets the route answer 200 rather than 201.
    duplicate: bool


class QueueFullError(Exception):
    def __init__(self, depth: int) -> None:
        super().__init__(f"queue depth {depth} is at the configured limit")
        self.depth = depth


def submit(db: Session, queue: JobQueue, *, request: JobCreate) -> Accepted:
    try:
        spec = handlers.get(request.job_type)
    except handlers.UnknownJobTypeError:
        metrics.jobs_rejected.labels("unknown_type").inc()
        raise

    # Rejected at the edge rather than at execution. The client finds out now, and a
    # batchable type is protected: a handler failure fails every job in the batch, so
    # one malformed payload reaching a worker would dead-letter its batch-mates.
    if spec.validate is not None:
        try:
            spec.validate(request.payload)
        except handlers.InvalidPayloadError:
            metrics.jobs_rejected.labels("invalid_payload").inc()
            raise

    if request.idempotency_key is not None:
        existing = jobs_repo.find_by_idempotency_key(db, request.idempotency_key)
        if existing is not None:
            metrics.jobs_deduplicated.inc()
            return Accepted(job=existing, duplicate=True)

    depth = queue.depth()
    metrics.queue_depth.set(depth)
    if depth >= settings.MAX_QUEUE_DEPTH:
        metrics.jobs_rejected.labels("queue_full").inc()
        raise QueueFullError(depth)

    try:
        job = jobs_repo.insert(
            db,
            job_type=request.job_type,
            payload=request.payload,
            idempotency_key=request.idempotency_key,
        )
        db.commit()
    except IntegrityError:
        # The lookup above is only a fast path. Two concurrent submissions with the
        # same key can both find nothing, and the unique index is what actually
        # enforces the guarantee, so a violation here means the other request won.
        db.rollback()
        if request.idempotency_key is None:
            raise
        winner = jobs_repo.find_by_idempotency_key(db, request.idempotency_key)
        if winner is None:
            raise
        metrics.jobs_deduplicated.inc()
        return Accepted(job=winner, duplicate=True)

    db.refresh(job)

    # Only now, with the row durable, is the id published. A signal sent first could
    # hand a worker an id whose transaction then rolled back. A signal that fails
    # here costs a delay: the sweep re-signals from Postgres, and the client still
    # gets the id of the job that exists.
    try:
        queue.signal(job.id)
    except Exception:
        logger.exception(
            "job %s is committed but its signal was not published; the sweep will",
            job.id,
        )
    metrics.jobs_submitted.labels(request.job_type).inc()
    return Accepted(job=job, duplicate=False)


def fetch(db: Session, job_id: UUID) -> Job | None:
    return jobs_repo.get(db, job_id)


def fetch_recent(db: Session, *, limit: int) -> Sequence[Job]:
    return jobs_repo.list_recent(db, limit=limit)
