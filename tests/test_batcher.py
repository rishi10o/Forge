"""Dynamic batching.

The clock and the sleep are injected, so these run in microseconds and assert the
policy exactly rather than approximately; a test that really slept for the window
would be slow and still only prove it slept for roughly long enough.
"""

from collections.abc import Iterator, Sequence
from uuid import UUID

import pytest
from sqlalchemy.orm import Session

from app import batcher, handlers
from app.handlers import HandlerRequest, JobResult
from app.repositories import jobs as jobs_repo
from app.repositories.jobs import Claim
from tests.conftest import ScopedSessions

BATCHABLE = "test-batchable"
SOLO = "test-solo"
WINDOW_MS = 50


class FakeClock:
    """A clock that only moves when something sleeps.

    Real time would make the assertions about which limit fired racy: on a loaded
    machine the window can elapse between two probes that were supposed to fit
    inside it.
    """

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def register_test_handlers() -> Iterator[None]:
    def run(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        return [{} for _ in requests]

    handlers.register(BATCHABLE, run, batchable=True)
    handlers.register(SOLO, run, batchable=False)
    yield
    handlers.unregister(BATCHABLE)
    handlers.unregister(SOLO)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _stage(db: Session, *, job_type: str, count: int) -> list[UUID]:
    ids: list[UUID] = []
    for n in range(count):
        ids.append(jobs_repo.insert(db, job_type=job_type, payload={"n": n}).id)
        db.commit()
    return ids


def _claim_first(db: Session, job_id: UUID) -> Claim:
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None
    return claim


def _collect(
    first: Claim,
    *,
    sessions: ScopedSessions,
    clock: FakeClock,
    size: int = 4,
    window_ms: int = WINDOW_MS,
) -> batcher.Batch:
    return batcher.collect(
        first,
        worker_id="w1",
        max_batch_size=size,
        max_wait_ms=window_ms,
        sessions=sessions,
        clock=clock,
        pause=clock.sleep,
    )


def test_a_full_batch_is_taken_without_waiting(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=4)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock)

    assert batch.size == 4
    assert batch.filled is True
    # Under load the size limit fires, so the wait costs nothing. That is the case
    # that matters: latency is only spent when there is no throughput to gain.
    assert clock.slept == []
    assert batch.waited_seconds == 0.0


def test_the_batch_is_capped_at_the_size_limit(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=10)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock, size=4)

    # Unbounded batching would make the first job in the batch wait out the service
    # time of every other job in it.
    assert batch.size == 4


def test_a_lone_job_gives_up_after_the_window(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    (job_id,) = _stage(db, job_type=BATCHABLE, count=1)
    first = _claim_first(db, job_id)

    batch = _collect(first, sessions=scoped_sessions, clock=clock)

    assert batch.size == 1
    assert batch.filled is False
    # Bounded, so a quiet system degrades to single-job execution instead of holding
    # the one job it has until company arrives.
    assert batch.waited_seconds == pytest.approx(WINDOW_MS / 1000)


def test_the_wait_never_overshoots_the_window(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    (job_id,) = _stage(db, job_type=BATCHABLE, count=1)
    first = _claim_first(db, job_id)

    batch = _collect(first, sessions=scoped_sessions, clock=clock)

    assert sum(clock.slept) <= WINDOW_MS / 1000
    assert batch.waited_seconds <= WINDOW_MS / 1000


def test_waiting_costs_a_bounded_number_of_queries(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    (job_id,) = _stage(db, job_type=BATCHABLE, count=1)
    first = _claim_first(db, job_id)

    _collect(first, sessions=scoped_sessions, clock=clock)

    # Bounded probes rather than a hot loop: spinning on the database for the whole
    # window would cost more than the batching saves.
    assert len(clock.slept) <= batcher._PROBES_PER_WINDOW


def test_a_partial_batch_is_taken_when_the_window_expires(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=2)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock, size=8)

    assert batch.size == 2
    assert batch.filled is False


def test_a_non_batchable_type_is_never_held_back(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=SOLO, count=4)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock)

    # Waiting would be pure added latency: the handler does the same work per item
    # however many it is given.
    assert batch.size == 1
    assert clock.slept == []


def test_a_batch_size_of_one_disables_batching(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=4)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock, size=1)

    assert batch.size == 1
    assert clock.slept == []


def test_a_batch_holds_only_the_requested_type(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=2)
    _stage(db, job_type=SOLO, count=4)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock, size=8)

    # A batch is one call to one handler, so a mixed batch would hand a handler
    # payloads it has no contract for.
    assert {claim.job_type for claim in batch.claims} == {BATCHABLE}


def test_every_job_in_the_batch_is_owned_by_this_worker(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=4)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock)

    tokens = {claim.token for claim in batch.claims}
    # Distinct tokens: each job is fenced independently, so one job being re-driven
    # mid-batch does not invalidate the others.
    assert len(tokens) == batch.size
    assert all(claim.attempts == 1 for claim in batch.claims)


def test_the_first_job_keeps_its_place_at_the_head(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    ids = _stage(db, job_type=BATCHABLE, count=4)
    first = _claim_first(db, ids[0])

    batch = _collect(first, sessions=scoped_sessions, clock=clock)

    # Results are scattered back by position, so the claim order is the contract.
    assert batch.claims[0].job_id == first.job_id


def test_a_shutdown_ends_the_wait_immediately(
    db: Session, scoped_sessions: ScopedSessions, clock: FakeClock
) -> None:
    (job_id,) = _stage(db, job_type=BATCHABLE, count=1)
    first = _claim_first(db, job_id)

    batch = batcher.collect(
        first,
        worker_id="w1",
        max_batch_size=8,
        max_wait_ms=WINDOW_MS,
        should_stop=lambda: True,
        sessions=scoped_sessions,
        clock=clock,
        pause=clock.sleep,
    )

    # A deploy should not have to wait out the batching window on every worker.
    assert batch.size == 1
    assert clock.slept == []
