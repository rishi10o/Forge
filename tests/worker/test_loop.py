"""The consumer loop, and what a stop signal does at each point in it.

Deploys are the most frequent interruption a worker sees, so each of these is a
routine event rather than an edge case. The loop is driven directly instead of
through a subprocess: a real SIGTERM would test the OS, and what needs testing is
what the loop does once the flag is set.
"""

import threading
import time
from collections.abc import Callable, Iterator, Sequence

import pytest
from sqlalchemy.orm import Session

from app import handlers
from app.handlers import HandlerRequest, JobResult
from app.models import Job, JobStatus
from app.queue import JobQueue
from app.repositories import jobs as jobs_repo
from tests.conftest import ScopedSessions
from worker import loop
from worker.shutdown import Shutdown

SLOW = "test-slow"
started = threading.Event()


class FakeShutdown(Shutdown):
    """A Shutdown driven by the test rather than by a real signal.

    `trip_after_checks` sets the flag on the nth read of `requested`, which is how a
    stop gets delivered at an exact point in the loop. A real SIGTERM arrives whenever
    the scheduler feels like it, and the interesting cases are single iterations of
    the loop. The loop reads the flag three times per job:

    1. the top of the while
    2. after a signal is popped, before the claim
    3. after the claim, before the handler runs
    """

    def __init__(self, *, trip_after_checks: int | None = None) -> None:
        self._requested_at: float | None = None
        self._checks = 0
        self._trip_after = trip_after_checks

    def request(self) -> None:
        self._requested_at = time.monotonic()

    @property
    def requested(self) -> bool:
        if self._requested_at is None:
            self._checks += 1
            if self._trip_after is not None and self._checks >= self._trip_after:
                self.request()
        return self._requested_at is not None


@pytest.fixture
def shutdown() -> FakeShutdown:
    return FakeShutdown()


@pytest.fixture(autouse=True)
def slow_handler() -> Iterator[None]:
    def run(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        started.set()
        time.sleep(0.2)
        return [{"done": True} for _ in requests]

    handlers.register(SLOW, run)
    started.clear()
    yield
    handlers.unregister(SLOW)


def _pending(db: Session, *, job_type: str = "echo") -> Job:
    job = jobs_repo.insert(db, job_type=job_type, payload={"message": "hi"})
    db.commit()
    return job


def _reload(db: Session, job: Job) -> Job:
    db.expire_all()
    refreshed = db.get(Job, job.id)
    assert refreshed is not None
    return refreshed


def test_the_loop_claims_and_runs_a_signalled_job(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions, shutdown: FakeShutdown
) -> None:
    job = _pending(db)
    queue.signal(job.id)

    thread = threading.Thread(
        target=loop.run,
        args=(queue, shutdown),
        kwargs={"worker_id": "w1", "sessions": scoped_sessions},
    )
    thread.start()
    _wait_until(lambda: _reload(db, job).status is JobStatus.done)
    shutdown.request()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert _reload(db, job).result == {"echo": {"message": "hi"}}
    # Acknowledged, so recovery has nothing left to reclaim.
    assert queue.recover_inflight(limit=10) == 0


def test_an_idle_worker_stops_promptly(
    queue: JobQueue, scoped_sessions: ScopedSessions, shutdown: FakeShutdown
) -> None:
    shutdown.request()

    loop.run(queue, shutdown, worker_id="w1", sessions=scoped_sessions)

    assert shutdown.requested


def test_a_worker_finishes_the_job_it_already_started(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions, shutdown: FakeShutdown
) -> None:
    """Abandoning it would be worse than finishing it.

    A running handler cannot be interrupted safely, and dropping it would leave the
    job locked until the visibility timeout expired before anyone retried it.
    """
    job = _pending(db, job_type=SLOW)
    queue.signal(job.id)

    thread = threading.Thread(
        target=loop.run,
        args=(queue, shutdown),
        kwargs={"worker_id": "w1", "sessions": scoped_sessions},
    )
    thread.start()
    assert started.wait(timeout=5)
    shutdown.request()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert _reload(db, job).status is JobStatus.done


def test_a_job_claimed_but_not_started_is_handed_back_without_a_penalty(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    """The stop lands between the claim and the handler.

    The job was taken but not touched, so it goes straight back. Charging it an
    attempt would mean a few deploys could dead-letter a perfectly healthy job.
    """
    job = _pending(db, job_type=SLOW)
    waiting = _pending(db)
    queue.signal(job.id)
    queue.signal(waiting.id)

    loop.run(
        queue,
        FakeShutdown(trip_after_checks=3),
        worker_id="w1",
        sessions=scoped_sessions,
    )

    assert not started.is_set(), "the handler should never have been entered"
    restored = _reload(db, job)
    assert restored.status is JobStatus.pending
    assert restored.attempts == 0
    assert restored.claim_token is None
    assert queue.recover_inflight(limit=10) == 0
    # Acked before the release, so the original signal is gone. The replacement
    # has to come back ahead of work that was already queued behind it.
    assert queue.wait_for_signal(timeout_seconds=1) == job.id
    assert queue.wait_for_signal(timeout_seconds=1) == waiting.id


def test_a_signal_popped_as_the_stop_arrives_is_put_back(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions
) -> None:
    """The stop lands between the pop and the claim.

    Leaving the id in flight would also be correct, since the sweep reclaims it, but
    every deploy would then add the sweep interval to whatever was mid-pop.
    """
    job = _pending(db)
    queue.signal(job.id)

    loop.run(
        queue,
        FakeShutdown(trip_after_checks=2),
        worker_id="w1",
        sessions=scoped_sessions,
    )

    assert queue.depth() == 1
    assert queue.recover_inflight(limit=10) == 0
    # Never claimed, so the next worker to pop it finds it untouched.
    restored = _reload(db, job)
    assert restored.status is JobStatus.pending
    assert restored.attempts == 0


def test_a_signal_for_a_job_someone_else_took_is_discarded(
    db: Session, queue: JobQueue, scoped_sessions: ScopedSessions, shutdown: FakeShutdown
) -> None:
    job = _pending(db)
    assert jobs_repo.claim(db, job_id=job.id, worker_id="other") is not None
    db.commit()
    queue.signal(job.id)

    thread = threading.Thread(
        target=loop.run,
        args=(queue, shutdown),
        kwargs={"worker_id": "w1", "sessions": scoped_sessions},
    )
    thread.start()
    _wait_until(lambda: queue.depth() == 0)
    shutdown.request()
    thread.join(timeout=10)

    # The signal is advisory and the claim is authoritative, so losing the race is a
    # normal outcome and not an error.
    assert not thread.is_alive()
    assert _reload(db, job).status is JobStatus.processing
    assert queue.recover_inflight(limit=10) == 0


def _wait_until(predicate: Callable[[], bool], *, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition was not met in time")
