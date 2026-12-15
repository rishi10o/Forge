"""Putting work back that nothing is coming for.

There are three ways a job can end up stranded, and one recovery path is not enough
to cover them.

1. A worker claimed a job and died. The row stays `processing` forever, because the
   only process that would have finished it is gone. Found by lock expiry.
2. A worker popped a signal and died before claiming. Redis no longer holds the id
   and Postgres still says `pending`, so a reaper that only looks at expired locks
   never sees it. Found by age.
3. A job failed and is waiting out its backoff. Re-signalling at failure time would
   only get the id popped long before the job became claimable. The stale scan cannot
   schedule it either: the failure write refreshes updated_at, and that scan ignores
   anything newer than its threshold, which is longer than a short backoff. A separate
   predicate picks up a retry once available_at has passed.

Case 2 is the one usually missed, and it is what makes the core invariant concrete:
the queue can be rebuilt from Postgres, so the system survives Redis being flushed.
"""

import logging
from dataclasses import dataclass

from app import metrics
from app.config import settings
from app.db import session_scope
from app.queue import JobQueue
from app.repositories import jobs as jobs_repo
from app.services.execution import SessionFactory

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SweepResult:
    reclaimed_signals: int
    requeued_expired: int
    dead_lettered: int
    signalled_due: int
    resignalled_stale: int

    @property
    def touched(self) -> int:
        return (
            self.reclaimed_signals
            + self.requeued_expired
            + self.dead_lettered
            + self.signalled_due
            + self.resignalled_stale
        )


def sweep(queue: JobQueue, *, sessions: SessionFactory = session_scope) -> SweepResult:
    """One pass of all three recovery paths.

    Safe to run from several processes at once: the reap takes row locks with SKIP
    LOCKED, and re-signalling an id that is already queued only produces a duplicate,
    which loses the claim race.
    """
    reclaimed = queue.recover_inflight(limit=settings.RECOVERY_BATCH_SIZE)

    with sessions() as db:
        expired = jobs_repo.reap_expired_locks(
            db,
            timeout_seconds=settings.VISIBILITY_TIMEOUT_SECONDS,
            max_attempts=settings.MAX_ATTEMPTS,
            limit=settings.RECOVERY_BATCH_SIZE,
        )
        # Read in the same transaction, but after the reap: rows the reap just moved
        # to pending have a fresh updated_at, so they cannot also match here and be
        # signalled twice. Due retries are removed from the stale list for the same
        # reason: one pass should publish an id once.
        requeued = set(expired.requeued)
        due = [
            job_id
            for job_id in jobs_repo.due_retry_ids(db, limit=settings.RECOVERY_BATCH_SIZE)
            if job_id not in requeued
        ]
        due_ids = set(due)
        stale = [
            job_id
            for job_id in jobs_repo.stale_pending_ids(
                db,
                older_than_seconds=settings.PENDING_SWEEP_AFTER_SECONDS,
                limit=settings.RECOVERY_BATCH_SIZE,
            )
            if job_id not in due_ids and job_id not in requeued
        ]
        db.commit()

    # Signals go out only after the transaction commits, for the same reason the API
    # commits before it signals: an id nobody can claim is worse than a late id.
    queue.signal_many(expired.requeued)
    queue.signal_many(due)
    if due:
        # After the publish, not before. Bumping updated_at is what stops the next
        # pass selecting the same retries, and doing it first would hide a retry
        # whose signal never left this process. Still-pending only: a job that
        # finished between the publish and here keeps the completion time it earned.
        with sessions() as db:
            jobs_repo.mark_signalled(db, due)
            db.commit()
    queue.signal_many(stale)

    metrics.jobs_recovered.labels("requeued").inc(len(expired.requeued))
    metrics.jobs_recovered.labels("dead_lettered").inc(len(expired.dead_lettered))
    metrics.jobs_recovered.labels("due_retry").inc(len(due))
    metrics.jobs_recovered.labels("resignalled").inc(len(stale))
    metrics.jobs_recovered.labels("reclaimed_signal").inc(reclaimed)

    result = SweepResult(
        reclaimed_signals=reclaimed,
        requeued_expired=len(expired.requeued),
        dead_lettered=len(expired.dead_lettered),
        signalled_due=len(due),
        resignalled_stale=len(stale),
    )
    if result.touched:
        logger.info(
            "recovery sweep: %d signals reclaimed, %d locks expired, "
            "%d dead-lettered, %d retries signalled, %d stale pending re-signalled",
            result.reclaimed_signals,
            result.requeued_expired,
            result.dead_lettered,
            result.signalled_due,
            result.resignalled_stale,
        )
    return result
