"""Visibility timeout, dead-lettering from the reaper, and the orphan sweep."""

import time
from uuid import UUID

from sqlalchemy.orm import Session

from app.models import Job, JobStatus
from app.repositories import jobs as jobs_repo


def _insert_pending(db: Session, *, count: int = 1) -> list[UUID]:
    ids = [jobs_repo.insert(db, job_type="echo", payload={"n": n}).id for n in range(count)]
    db.commit()
    return ids


def test_expired_lock_returns_the_job_to_pending(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="dead-worker")
    db.commit()
    assert claim is not None

    # timeout_seconds=0 stands in for waiting out the real visibility timeout. The
    # comparison under test is `locked_at < now() - interval`, which holds either way.
    outcome = jobs_repo.reap_expired_locks(db, timeout_seconds=0, max_attempts=3, limit=10)
    db.commit()

    assert outcome.requeued == (job_id,)
    assert outcome.dead_lettered == ()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.status is JobStatus.pending
    assert job.locked_at is None
    assert job.locked_by is None
    # Clearing the token is the other half of the fence: the old owner is now locked out.
    assert job.claim_token is None


def test_reaping_fences_out_the_previous_owner(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    zombie = jobs_repo.claim(db, job_id=job_id, worker_id="zombie")
    db.commit()
    assert zombie is not None

    jobs_repo.reap_expired_locks(db, timeout_seconds=0, max_attempts=3, limit=10)
    db.commit()
    survivor = jobs_repo.claim(db, job_id=job_id, worker_id="survivor")
    db.commit()
    assert survivor is not None
    jobs_repo.complete(db, job_id=job_id, token=survivor.token, result={"by": "survivor"})
    db.commit()

    # The zombie finishes late and tries to write. It must not win.
    assert (
        jobs_repo.complete(db, job_id=job_id, token=zombie.token, result={"by": "zombie"}) is None
    )
    db.commit()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.result == {"by": "survivor"}


def test_a_healthy_lock_is_left_alone(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    jobs_repo.claim(db, job_id=job_id, worker_id="busy-worker")
    db.commit()

    outcome = jobs_repo.reap_expired_locks(db, timeout_seconds=300, max_attempts=3, limit=10)
    db.commit()

    assert outcome.requeued == ()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.status is JobStatus.processing


def test_reaper_dead_letters_a_job_that_keeps_killing_its_worker(db: Session) -> None:
    """A poison job must not be re-driven forever.

    Its worker dies rather than failing, so the failure path never runs and never
    counts against the budget. Because attempts are counted at claim time, the reaper
    can see the budget is spent.
    """
    (job_id,) = _insert_pending(db)

    for _ in range(3):
        assert jobs_repo.claim(db, job_id=job_id, worker_id="doomed") is not None
        db.commit()
        outcome = jobs_repo.reap_expired_locks(db, timeout_seconds=0, max_attempts=3, limit=10)
        db.commit()

    assert outcome.dead_lettered == (job_id,)
    assert outcome.requeued == ()

    db.expire_all()
    job = db.get(Job, job_id)
    assert job is not None
    assert job.status is JobStatus.failed
    assert job.attempts == 3
    assert job.last_error is not None


def test_stale_pending_finds_a_job_whose_signal_was_lost(db: Session) -> None:
    (job_id,) = _insert_pending(db)

    # Never claimed, so there is no lock to expire and the reaper cannot see it. Age
    # is the only symptom available.
    assert jobs_repo.stale_pending_ids(db, older_than_seconds=0, limit=10) == [job_id]


def test_stale_pending_ignores_a_job_that_has_only_just_arrived(db: Session) -> None:
    _insert_pending(db)

    assert jobs_repo.stale_pending_ids(db, older_than_seconds=60, limit=10) == []


def test_stale_pending_ignores_a_job_still_waiting_out_its_backoff(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None
    jobs_repo.release_for_retry(
        db, job_id=job_id, token=claim.token, error="boom", delay_seconds=300
    )
    db.commit()

    # Re-signalling it now would have the id popped long before it is claimable.
    assert jobs_repo.stale_pending_ids(db, older_than_seconds=0, limit=10) == []
    assert list(jobs_repo.due_retry_ids(db, limit=10)) == []


def test_a_due_retry_is_visible_before_the_stale_window(db: Session) -> None:
    """The stale window is for lost signals, and it is longer than a short backoff.

    The failure write refreshes updated_at, so a retry that is already claimable
    still looks new to that scan. Scheduling it from there would round every short
    backoff up to the window.
    """
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None
    jobs_repo.release_for_retry(
        db, job_id=job_id, token=claim.token, error="boom", delay_seconds=0.2
    )
    db.commit()

    time.sleep(0.3)

    assert jobs_repo.stale_pending_ids(db, older_than_seconds=30, limit=10) == []
    assert list(jobs_repo.due_retry_ids(db, limit=10)) == [job_id]


def test_marking_a_signal_leaves_a_finished_job_alone(db: Session) -> None:
    """updated_at on a done job is the completion time a benchmark reads back."""
    (job_id,) = _insert_pending(db)
    claim = jobs_repo.claim(db, job_id=job_id, worker_id="w1")
    db.commit()
    assert claim is not None
    assert jobs_repo.complete(db, job_id=job_id, token=claim.token, result={"ok": True}) is not None
    db.commit()

    db.expire_all()
    finished = db.get(Job, job_id)
    assert finished is not None
    stamped = finished.updated_at

    jobs_repo.mark_signalled(db, [job_id])
    db.commit()

    db.expire_all()
    again = db.get(Job, job_id)
    assert again is not None
    assert again.updated_at == stamped
    assert again.status is JobStatus.done


def test_reap_does_not_re_signal_rows_it_just_moved(db: Session) -> None:
    (job_id,) = _insert_pending(db)
    jobs_repo.claim(db, job_id=job_id, worker_id="dead")
    db.commit()

    jobs_repo.reap_expired_locks(db, timeout_seconds=0, max_attempts=3, limit=10)
    # The reaped row is pending again but its updated_at is fresh, so the sweep in
    # the same pass must not also claim to have found it.
    assert jobs_repo.stale_pending_ids(db, older_than_seconds=5, limit=10) == []
