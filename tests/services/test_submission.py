"""Accepting work: deduplication, durability ordering, and load shedding."""

import threading
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app import handlers
from app.config import settings
from app.models import JobStatus
from app.queue import JobQueue
from app.repositories import jobs as jobs_repo
from app.schemas import JobCreate
from app.services import submission
from tests.conftest import SessionFactory

KEY = "order-4817"


def test_submitting_stores_the_job_and_signals_it(db: Session, queue: JobQueue) -> None:
    accepted = submission.submit(db, queue, request=JobCreate(job_type="echo", payload={"a": 1}))

    assert accepted.duplicate is False
    assert accepted.job.status is JobStatus.pending
    assert accepted.job.attempts == 0
    # The row is durable before the id is published, so a signal lost after this
    # point costs a delay rather than the job.
    assert jobs_repo.get(db, accepted.job.id) is not None
    assert queue.wait_for_signal(timeout_seconds=1) == accepted.job.id


def test_an_unknown_job_type_is_refused_before_anything_is_written(
    db: Session, queue: JobQueue
) -> None:
    with pytest.raises(handlers.UnknownJobTypeError):
        submission.submit(db, queue, request=JobCreate(job_type="nope", payload={}))

    assert jobs_repo.list_recent(db, limit=10) == []
    assert queue.depth() == 0


def test_resubmitting_the_same_key_returns_the_original_job(db: Session, queue: JobQueue) -> None:
    first = submission.submit(
        db, queue, request=JobCreate(job_type="echo", payload={"a": 1}, idempotency_key=KEY)
    )

    second = submission.submit(
        db, queue, request=JobCreate(job_type="echo", payload={"a": 2}, idempotency_key=KEY)
    )

    assert second.duplicate is True
    assert second.job.id == first.job.id
    # The retried payload is ignored: the first submission is the one that counts.
    assert second.job.payload == {"a": 1}
    assert len(jobs_repo.list_recent(db, limit=10)) == 1


def test_a_duplicate_submission_queues_no_extra_work(db: Session, queue: JobQueue) -> None:
    request = JobCreate(job_type="echo", payload={}, idempotency_key=KEY)
    accepted = submission.submit(db, queue, request=request)
    assert queue.wait_for_signal(timeout_seconds=1) == accepted.job.id
    queue.ack(accepted.job.id)

    submission.submit(db, queue, request=request)

    assert queue.depth() == 0


def test_concurrent_submissions_with_one_key_create_one_job(
    db: Session, queue: JobQueue, sessions: SessionFactory
) -> None:
    """The lookup races; the unique index is the actual guarantee.

    Two requests can both find nothing and both insert. Only the constraint decides,
    and the loser has to recover by reading back the winner rather than erroring.
    """
    attempts = 8
    barrier = threading.Barrier(attempts)
    outcomes: list[submission.Accepted] = []
    lock = threading.Lock()

    def submit() -> None:
        request = JobCreate(job_type="echo", payload={}, idempotency_key=KEY)
        with sessions() as session:
            barrier.wait()
            accepted = submission.submit(session, queue, request=request)
        with lock:
            outcomes.append(accepted)

    threads = [threading.Thread(target=submit) for _ in range(attempts)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(outcomes) == attempts
    assert len({accepted.job.id for accepted in outcomes}) == 1
    assert sum(1 for accepted in outcomes if not accepted.duplicate) == 1
    assert len(jobs_repo.list_recent(db, limit=20)) == 1


def test_submissions_without_a_key_are_never_deduplicated(db: Session, queue: JobQueue) -> None:
    request = JobCreate(job_type="echo", payload={})

    first = submission.submit(db, queue, request=request)
    second = submission.submit(db, queue, request=request)

    # The column is unique but nullable, and Postgres permits repeated NULLs, so
    # callers who supply no key simply opt out instead of colliding on "no key".
    assert first.job.id != second.job.id
    assert second.duplicate is False


def test_a_full_queue_is_refused_rather_than_accepted(
    db: Session, queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MAX_QUEUE_DEPTH", 2)
    for _ in range(2):
        submission.submit(db, queue, request=JobCreate(job_type="echo", payload={}))

    with pytest.raises(submission.QueueFullError) as caught:
        submission.submit(db, queue, request=JobCreate(job_type="echo", payload={}))

    assert caught.value.depth == 2
    # Shedding has to mean nothing was written, or the backlog keeps growing in
    # Postgres while the client is being told to back off.
    assert len(jobs_repo.list_recent(db, limit=10)) == 2


def test_a_known_key_is_honoured_even_when_the_queue_is_full(
    db: Session, queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry of accepted work must not be rejected.

    The client is asking about a job that already exists, so answering 429 would be
    misleading: there is no new work to shed.
    """
    first = submission.submit(
        db, queue, request=JobCreate(job_type="echo", payload={}, idempotency_key=KEY)
    )
    monkeypatch.setattr(settings, "MAX_QUEUE_DEPTH", 1)

    repeat = submission.submit(
        db, queue, request=JobCreate(job_type="echo", payload={}, idempotency_key=KEY)
    )

    assert repeat.job.id == first.job.id
    assert repeat.duplicate is True


def test_a_failed_signal_still_returns_the_committed_job(
    db: Session, queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row is already durable. Failing the request would invite a second copy."""

    def boom(_job_id: object) -> None:
        raise ConnectionError("redis down")

    monkeypatch.setattr(queue, "signal", boom)

    accepted = submission.submit(db, queue, request=JobCreate(job_type="echo", payload={"a": 1}))

    assert accepted.duplicate is False
    assert jobs_repo.get(db, accepted.job.id) is not None
    assert queue.depth() == 0


def test_fetch_returns_none_for_an_unknown_id(db: Session) -> None:
    assert submission.fetch(db, uuid4()) is None


def test_recent_jobs_come_back_newest_first(db: Session, queue: JobQueue) -> None:
    ids = [
        submission.submit(db, queue, request=JobCreate(job_type="echo", payload={"n": n})).job.id
        for n in range(3)
    ]

    recent = submission.fetch_recent(db, limit=2)

    assert [job.id for job in recent] == list(reversed(ids))[:2]
