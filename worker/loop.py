"""The consumer loop.

Wait for a signal, claim the job it names, run it, record the outcome. Everything
that makes that safe under concurrency lives in app/repositories/jobs.py and
app/services/execution.py; this module is only the ordering.

The ordering matters in one place: the signal is acknowledged after the claim
commits, not before. Dying between the two leaves a duplicate signal, which the next
worker's claim rejects. Acknowledging first would lose the signal instead, and the
job would wait for the recovery sweep. Given the choice, prefer the duplicate.
"""

import logging

from app import batcher
from app.config import settings
from app.db import session_scope
from app.queue import JobQueue
from app.services import execution
from app.services.execution import SessionFactory
from worker.shutdown import Shutdown

logger = logging.getLogger(__name__)


def run(
    queue: JobQueue,
    shutdown: Shutdown,
    *,
    worker_id: str,
    sessions: SessionFactory = session_scope,
) -> None:
    logger.info("worker %s started", worker_id)
    while not shutdown.requested:
        job_id = queue.wait_for_signal(timeout_seconds=settings.QUEUE_POP_TIMEOUT_SECONDS)
        if job_id is None:
            continue

        if shutdown.requested:
            # Popped just as the stop arrived. The id is ours and nobody else can see
            # it, so put it back rather than leaving it for the recovery sweep.
            queue.restore(job_id)
            break

        claim = execution.claim_one(job_id, worker_id=worker_id, sessions=sessions)
        queue.ack(job_id)

        if claim is None:
            # Another worker claimed it first, or its backoff has not elapsed. Both
            # are normal: the signal is advisory, the claim is authoritative.
            logger.debug("job %s was not claimable", job_id)
            continue

        if shutdown.requested:
            # The claim already acked the signal, so releasing the row alone would
            # leave it pending with nothing pointing at it until the stale sweep.
            # Back to the front: this id had already been reached, and a deploy
            # should not send it behind the backlog.
            if execution.release(claim, sessions=sessions):
                try:
                    queue.signal_first(claim.job_id)
                except Exception:
                    logger.exception(
                        "released job %s but could not signal it; the sweep will",
                        claim.job_id,
                    )
                logger.info("released job %s unstarted", claim.job_id)
            else:
                logger.info("job %s was no longer ours to release", claim.job_id)
            break

        try:
            batch = batcher.collect(
                claim,
                worker_id=worker_id,
                should_stop=lambda: shutdown.requested,
                sessions=sessions,
            )
            settled = execution.execute(batch.claims, sessions=sessions)
        except Exception:
            # The claim is already committed and the signal already acked, so dying
            # here only delays the same recovery the visibility timeout performs.
            # The job stays locked until that timeout; the loop keeps taking work.
            logger.exception(
                "worker %s failed while running job %s; it stays locked until the "
                "visibility timeout",
                worker_id,
                claim.job_id,
            )
            continue

        for item in settled:
            logger.info(
                "job %s -> %s (attempt %d/%d, batch of %d)%s",
                item.job_id,
                item.status,
                item.attempts,
                settings.MAX_ATTEMPTS,
                batch.size,
                " [fenced, result discarded]" if item.fenced else "",
            )

    shutdown.report(budget_seconds=settings.SHUTDOWN_DRAIN_SECONDS)
    logger.info("worker %s stopped", worker_id)
