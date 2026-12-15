"""The sweep, with Postgres and Redis together.

The property under test is the core invariant: the Redis queue is a cache of
Postgres and is rebuildable from it. The strong version of that is the last test --
flush Redis entirely and lose no work.
"""

import time

import pytest
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Job, JobStatus
from app.queue import JobQueue
from app.repositories import jobs as jobs_repo
from app.services import recovery
from tests.conftest import ScopedSessions


@pytest.fixture(autouse=True)
def immediate_sweeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapses both timeouts to zero, so the test does not wait out real ones."""
    monkeypatch.setattr(settings, "VISIBILITY_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(settings, "PENDING_SWEEP_AFTER_SECONDS", 0.0)


def _pending(db: Session, *, count: int = 1) -> list[Job]:
    jobs = [jobs_repo.insert(db, job_type="echo", payload={"n": n}) for n in range(count)]
    db.commit()
    return jobs


def test_a_crashed_workers_job_is_requeued(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    (job,) = _pending(db)
    jobs_repo.claim(db, job_id=job.id, worker_id="crashed")
    db.commit()

    result = recovery.sweep(queue, sessions=scoped_sessions)

    assert result.requeued_expired == 1
    assert queue.wait_for_signal(timeout_seconds=1) == job.id
    db.expire_all()
    assert db.get(Job, job.id).status is JobStatus.pending  # type: ignore[union-attr]


def test_a_lost_signal_is_replaced(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    """A job popped from Redis by a worker that then died before claiming.

    It is still pending in Postgres, so there is no lock to expire and the reaper
    will never look at it. Age is the only symptom, which is what the sweep uses.
    """
    (job,) = _pending(db)

    result = recovery.sweep(queue, sessions=scoped_sessions)

    assert result.resignalled_stale == 1
    assert queue.wait_for_signal(timeout_seconds=1) == job.id


def test_an_abandoned_in_flight_signal_is_returned(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    (job,) = _pending(db)
    queue.signal(job.id)
    queue.wait_for_signal(timeout_seconds=1)

    result = recovery.sweep(queue, sessions=scoped_sessions)

    assert result.reclaimed_signals == 1
    assert queue.wait_for_signal(timeout_seconds=1) == job.id


def test_the_sweep_dead_letters_a_job_that_has_used_every_attempt(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    (job,) = _pending(db)
    job.attempts = settings.MAX_ATTEMPTS - 1
    db.commit()
    jobs_repo.claim(db, job_id=job.id, worker_id="doomed")
    db.commit()

    result = recovery.sweep(queue, sessions=scoped_sessions)

    assert result.dead_lettered == 1
    assert result.requeued_expired == 0
    db.expire_all()
    assert db.get(Job, job.id).status is JobStatus.failed  # type: ignore[union-attr]
    # A dead-lettered job must not be signalled: nothing is coming back for it.
    assert queue.depth() == 0


def test_a_sweep_with_nothing_to_do_reports_nothing(
    queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    result = recovery.sweep(queue, sessions=scoped_sessions)

    assert result.touched == 0


def test_repeated_sweeps_do_not_accumulate_work(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    (job,) = _pending(db)
    jobs_repo.claim(db, job_id=job.id, worker_id="crashed")
    db.commit()

    first = recovery.sweep(queue, sessions=scoped_sessions)
    second = recovery.sweep(queue, sessions=scoped_sessions)

    assert first.requeued_expired == 1
    # The second pass finds the row already pending. It may re-signal it, which is
    # harmless, but it must not reap it a second time or the attempt budget would
    # drain without any work being done.
    assert second.requeued_expired == 0


def test_the_queue_can_be_rebuilt_from_postgres_alone(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    """Losing Redis entirely must cost latency, not work."""
    jobs = _pending(db, count=5)
    for job in jobs:
        queue.signal(job.id)
    claimed = jobs[0]
    jobs_repo.claim(db, job_id=claimed.id, worker_id="crashed")
    db.commit()

    queue._client.flushdb()  # the whole transport, gone
    assert queue.depth() == 0

    recovery.sweep(queue, sessions=scoped_sessions)

    signalled = {queue.wait_for_signal(timeout_seconds=1) for _ in range(5)}
    assert signalled == {job.id for job in jobs}


def test_a_due_retry_is_signalled_without_waiting_out_the_stale_window(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "PENDING_SWEEP_AFTER_SECONDS", 30.0)
    (job,) = _pending(db)
    claim = jobs_repo.claim(db, job_id=job.id, worker_id="w1")
    db.commit()
    assert claim is not None
    jobs_repo.release_for_retry(
        db, job_id=job.id, token=claim.token, error="boom", delay_seconds=0.2
    )
    db.commit()
    time.sleep(0.3)

    first = recovery.sweep(queue, sessions=scoped_sessions)

    assert first.signalled_due == 1
    assert first.resignalled_stale == 0
    assert queue.wait_for_signal(timeout_seconds=1) == job.id
    queue.ack(job.id)

    # Published once. A second pass must not append another copy of the same id.
    second = recovery.sweep(queue, sessions=scoped_sessions)
    assert second.signalled_due == 0
    assert second.resignalled_stale == 0
    assert second.reclaimed_signals == 0
    assert queue.depth() == 0
