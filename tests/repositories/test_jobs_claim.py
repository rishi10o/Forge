"""The atomic claim, exercised with real concurrent connections.

These are the tests that justify the design. A single-threaded test of `claim()` only
proves the happy path; the guarantee is about what happens when several connections
issue the same statement at the same instant, so the tests use threads and a barrier
to line them up.
"""

import threading
from collections.abc import Callable
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.models import Job, JobStatus
from app.repositories import jobs as jobs_repo
from tests.conftest import SessionFactory

WORKERS = 8


def _insert_pending(db: Session, *, job_type: str = "echo", count: int = 1) -> list[UUID]:
    """Inserts one job per transaction, as the submission path does.

    Committing between rows matters for anything asserting order: `now()` is the
    transaction's start time, so rows inserted in one transaction all share a
    `created_at` and their relative order is arbitrary.
    """
    ids: list[UUID] = []
    for n in range(count):
        ids.append(jobs_repo.insert(db, job_type=job_type, payload={"n": n}).id)
        db.commit()
    return ids


def _race[T](work: Callable[[int], T], *, times: int = WORKERS) -> list[T]:
    """Runs `work` on `times` threads released simultaneously.

    The barrier matters: without it the threads start far enough apart that the first
    one commits before the others begin, and the test passes for the wrong reason.
    """
    barrier = threading.Barrier(times)
    results: dict[int, T] = {}
    lock = threading.Lock()

    def runner(index: int) -> None:
        barrier.wait()
        value = work(index)
        with lock:
            results[index] = value

    threads = [threading.Thread(target=runner, args=(i,)) for i in range(times)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [results[index] for index in range(times)]


def test_concurrent_claim_of_one_job_has_exactly_one_winner(
    db: Session, sessions: SessionFactory
) -> None:
    (job_id,) = _insert_pending(db)

    def claim(index: int) -> jobs_repo.Claim | None:
        with sessions() as session:
            claimed = jobs_repo.claim(session, job_id=job_id, worker_id=f"w{index}")
            session.commit()
            return claimed

    winners = [claim for claim in _race(claim) if claim is not None]

    assert len(winners) == 1, "two workers claimed the same job"

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.status is JobStatus.processing
    # Incremented exactly once, by the winner. A losing claim must not touch the row.
    assert job.attempts == 1


def test_claim_returns_the_payload_and_a_fresh_token(db: Session) -> None:
    (job_id,) = _insert_pending(db)

    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()

    assert claim is not None
    assert claim.job_id == job_id
    assert claim.job_type == "echo"
    assert claim.payload == {"n": 0}
    assert claim.attempts == 1
    assert isinstance(claim.token, UUID)


def test_each_claim_mints_a_different_token(db: Session) -> None:
    (job_id,) = _insert_pending(db)

    first = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert first is not None

    jobs_repo.release_for_retry(db, job_id=job_id, token=first.token, error="boom", delay_seconds=0)
    db.commit()

    second = jobs_repo.claim(db, job_id=job_id, worker_id="w2")
    db.commit()
    assert second is not None

    # A reused token would make the fencing guard useless: the previous owner's
    # completion would still match.
    assert second.token != first.token


def test_claim_skips_a_job_whose_backoff_has_not_elapsed(db: Session) -> None:
    (job_id,) = _insert_pending(db)

    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None

    jobs_repo.release_for_retry(
        db, job_id=job_id, token=claim.token, error="boom", delay_seconds=300
    )
    db.commit()

    assert jobs_repo.claim(db, job_id=job_id, worker_id="w2") is None


def test_claim_rejects_a_job_that_is_already_done(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None
    jobs_repo.complete(db, job_id=job_id, token=claim.token, result={"ok": True})
    db.commit()

    assert jobs_repo.claim(db, job_id=job_id, worker_id="w2") is None


def test_concurrent_scan_claims_never_overlap(db: Session, sessions: SessionFactory) -> None:
    """SKIP LOCKED must spread the pool across rows, not serialise it onto one."""
    ids = _insert_pending(db, count=WORKERS)

    def claim_two(index: int) -> list[UUID]:
        with sessions() as session:
            claims = jobs_repo.claim_next(session, worker_id=f"w{index}", limit=2)
            session.commit()
            return [claim.job_id for claim in claims]

    batches = _race(claim_two)
    claimed = [job_id for batch in batches for job_id in batch]

    assert len(claimed) == len(set(claimed)), "a job was handed to two workers"
    assert set(claimed) == set(ids), "some jobs were never claimed"


def test_scan_claim_can_filter_by_job_type(db: Session) -> None:
    _insert_pending(db, job_type="echo", count=2)
    _insert_pending(db, job_type="sleep", count=3)

    claims = jobs_repo.claim_next(db, worker_id="w1", limit=10, job_type="sleep")
    db.commit()

    assert len(claims) == 3
    assert {claim.job_type for claim in claims} == {"sleep"}


def test_scan_claim_takes_the_oldest_jobs(db: Session) -> None:
    oldest, middle, newest = _insert_pending(db, count=3)

    claims = jobs_repo.claim_next(db, worker_id="w1", limit=2)
    db.commit()

    # Which rows are chosen is the guarantee. The order they come back in is not:
    # RETURNING emits rows in the order the UPDATE happened to touch them, not the
    # inner query's ORDER BY.
    assert {claim.job_id for claim in claims} == {oldest, middle}
    assert db.get(Job, newest).status is JobStatus.pending  # type: ignore[union-attr]


def test_complete_requires_the_current_token(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None

    assert jobs_repo.complete(db, job_id=job_id, token=uuid4(), result={"ok": True}) is None
    db.commit()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.status is JobStatus.processing
    assert job.result is None


def test_completing_twice_is_a_no_op_the_second_time(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None

    assert jobs_repo.complete(db, job_id=job_id, token=claim.token, result={"n": 1}) is not None
    db.commit()
    assert jobs_repo.complete(db, job_id=job_id, token=claim.token, result={"n": 2}) is None
    db.commit()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.result == {"n": 1}


def test_release_hands_the_job_back_without_charging_an_attempt(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None
    assert claim.attempts == 1

    assert jobs_repo.release(db, job_id=job_id, token=claim.token) is True
    db.commit()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.status is JobStatus.pending
    # A deploy must not spend one of the job's retries.
    assert job.attempts == 0
    assert job.claim_token is None
