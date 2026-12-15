"""Retries, dead-lettering, and the fencing guard, through the service layer."""

from collections.abc import Iterator, Sequence
from uuid import UUID

import pytest
from sqlalchemy.orm import Session

from app import handlers
from app.config import settings
from app.handlers import HandlerRequest, JobResult, PermanentError
from app.models import Job, JobStatus
from app.repositories import jobs as jobs_repo
from app.services import execution
from tests.conftest import ScopedSessions

FLAKY = "test-flaky"
EXPLODING = "test-exploding"
INVALID = "test-invalid"
COUNTING = "test-counting"
MISCOUNTING = "test-miscounting"

calls: list[int] = []


@pytest.fixture(autouse=True)
def register_test_handlers() -> Iterator[None]:
    """Handlers that fail on demand, so the retry paths can be driven deliberately."""

    def exploding(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        raise RuntimeError("dependency unavailable")

    def invalid(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        raise PermanentError("payload will never be valid")

    def counting(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        calls.append(len(requests))
        return [{"n": index} for index in range(len(requests))]

    def miscounting(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        return [{"only": "one"}]

    handlers.register(EXPLODING, exploding)
    handlers.register(INVALID, invalid)
    handlers.register(COUNTING, counting)
    handlers.register(MISCOUNTING, miscounting)
    calls.clear()
    yield
    for job_type in (EXPLODING, INVALID, COUNTING, MISCOUNTING):
        handlers.unregister(job_type)


def _claim(db: Session, *, job_type: str, attempts: int = 0) -> jobs_repo.Claim:
    job = jobs_repo.insert(db, job_type=job_type, payload={})
    if attempts:
        job.attempts = attempts
    db.commit()
    claim = jobs_repo.claim(db, job_id=job.id, worker_id="w1")
    db.commit()
    assert claim is not None
    return claim


def _reload(db: Session, job_id: UUID) -> Job:
    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    return job


def test_success_writes_the_result_and_marks_the_job_done(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    claim = _claim(db, job_type=COUNTING)

    settled = execution.execute([claim], sessions=scoped_sessions)[0]

    assert settled.status is JobStatus.done
    assert settled.fenced is False
    job = _reload(db, claim.job_id)
    assert job.status is JobStatus.done
    assert job.result == {"n": 0}
    assert job.last_error is None


def test_transient_failure_schedules_a_retry(db: Session, scoped_sessions: ScopedSessions) -> None:
    claim = _claim(db, job_type=EXPLODING)

    settled = execution.execute([claim], sessions=scoped_sessions)[0]

    assert settled.status is JobStatus.pending
    job = _reload(db, claim.job_id)
    assert job.status is JobStatus.pending
    assert "dependency unavailable" in (job.last_error or "")
    # Unclaimable until the backoff elapses, which is what makes the delay apply to
    # the whole pool rather than to one process.
    assert job.available_at > job.updated_at
    assert jobs_repo.claim(db, job_id=claim.job_id, worker_id="w2") is None


def test_transient_failure_dead_letters_once_attempts_run_out(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    claim = _claim(db, job_type=EXPLODING, attempts=settings.MAX_ATTEMPTS - 1)

    settled = execution.execute([claim], sessions=scoped_sessions)[0]

    assert settled.status is JobStatus.failed
    job = _reload(db, claim.job_id)
    assert job.status is JobStatus.failed
    assert job.attempts == settings.MAX_ATTEMPTS


def test_permanent_failure_skips_the_retries_entirely(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    """A malformed payload fails identically every time.

    Retrying it only delays the signal that it is broken while occupying capacity.
    """
    claim = _claim(db, job_type=INVALID)

    settled = execution.execute([claim], sessions=scoped_sessions)[0]

    assert settled.status is JobStatus.failed
    job = _reload(db, claim.job_id)
    assert job.status is JobStatus.failed
    assert job.attempts == 1
    assert "never be valid" in (job.last_error or "")


def test_a_fenced_worker_cannot_overwrite_the_current_result(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    zombie = _claim(db, job_type=COUNTING)

    jobs_repo.reap_expired_locks(db, timeout_seconds=0, max_attempts=9, limit=10)
    db.commit()
    survivor = jobs_repo.claim(db, job_id=zombie.job_id, worker_id="w2")
    db.commit()
    assert survivor is not None
    jobs_repo.complete(db, job_id=survivor.job_id, token=survivor.token, result={"by": "w2"})
    db.commit()

    settled = execution.execute([zombie], sessions=scoped_sessions)[0]

    assert settled.fenced is True
    assert _reload(db, zombie.job_id).result == {"by": "w2"}


def test_a_fenced_failure_cannot_reopen_a_finished_job(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    zombie = _claim(db, job_type=EXPLODING)

    jobs_repo.reap_expired_locks(db, timeout_seconds=0, max_attempts=9, limit=10)
    db.commit()
    survivor = jobs_repo.claim(db, job_id=zombie.job_id, worker_id="w2")
    db.commit()
    assert survivor is not None
    jobs_repo.complete(db, job_id=survivor.job_id, token=survivor.token, result={"by": "w2"})
    db.commit()

    settled = execution.execute([zombie], sessions=scoped_sessions)[0]

    assert settled.fenced is True
    job = _reload(db, zombie.job_id)
    assert job.status is JobStatus.done
    assert job.result == {"by": "w2"}


def test_a_batch_reaches_the_handler_as_one_call(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    claims = [_claim(db, job_type=COUNTING) for _ in range(4)]

    settled = execution.execute(claims, sessions=scoped_sessions)

    assert calls == [4], "the batch was not handed over in a single call"
    assert [item.status for item in settled] == [JobStatus.done] * 4
    assert [_reload(db, claim.job_id).result for claim in claims] == [
        {"n": 0},
        {"n": 1},
        {"n": 2},
        {"n": 3},
    ]


def test_a_failing_batch_gives_every_job_its_own_retry(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    claims = [_claim(db, job_type=EXPLODING) for _ in range(3)]

    settled = execution.execute(claims, sessions=scoped_sessions)

    assert [item.status for item in settled] == [JobStatus.pending] * 3
    delays = {_reload(db, claim.job_id).available_at for claim in claims}
    # Jittered independently, so a poison input ends up alone in a later batch instead
    # of dragging the others down with it forever.
    assert len(delays) > 1


def test_a_handler_returning_the_wrong_number_of_results_is_a_permanent_failure(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    claims = [_claim(db, job_type=MISCOUNTING) for _ in range(2)]

    settled = execution.execute(claims, sessions=scoped_sessions)

    # Scattering results by position is only safe if the count matches; guessing which
    # job got which result would silently give jobs each other's answers.
    assert [item.status for item in settled] == [JobStatus.failed] * 2


def test_execute_with_no_claims_does_nothing(scoped_sessions: ScopedSessions) -> None:
    assert execution.execute([], sessions=scoped_sessions) == []


def test_release_returns_a_claimed_job_and_refunds_the_attempt(
    db: Session, scoped_sessions: ScopedSessions
) -> None:
    claim = _claim(db, job_type=COUNTING)

    assert execution.release(claim, sessions=scoped_sessions) is True

    job = _reload(db, claim.job_id)
    assert job.status is JobStatus.pending
    assert job.attempts == 0
