"""The Redis transport.

Redis is allowed to be wrong, so these tests are mostly about the two failure modes
being the harmless ones: a signal may be duplicated, and a signal may be delayed,
but a popped signal must not vanish if the worker holding it dies.
"""

from uuid import uuid4

from app.queue import JobQueue

TIMEOUT = 1


def test_a_signal_is_delivered(queue: JobQueue) -> None:
    job_id = uuid4()

    queue.signal(job_id)

    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == job_id


def test_signals_are_delivered_oldest_first(queue: JobQueue) -> None:
    ids = [uuid4() for _ in range(3)]
    for job_id in ids:
        queue.signal(job_id)

    popped = [queue.wait_for_signal(timeout_seconds=TIMEOUT) for _ in ids]

    # Pushing and popping the same end would make this a stack, and the oldest jobs
    # would starve at the bottom of a backlog.
    assert popped == ids


def test_waiting_on_an_empty_queue_gives_up_instead_of_blocking_forever(
    queue: JobQueue,
) -> None:
    # The bound is what lets a worker notice a stop flag; PEP 475 means a signal
    # arriving mid-block resumes the syscall rather than interrupting it.
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) is None


def test_a_popped_signal_is_held_in_flight_until_acknowledged(queue: JobQueue) -> None:
    job_id = uuid4()
    queue.signal(job_id)
    queue.wait_for_signal(timeout_seconds=TIMEOUT)

    # Still recorded somewhere: a worker that dies here must leave a trace, which is
    # why the pop is a move and not a plain BLPOP.
    assert queue.recover_inflight(limit=10) == 1
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == job_id


def test_acknowledging_removes_the_signal_for_good(queue: JobQueue) -> None:
    job_id = uuid4()
    queue.signal(job_id)
    queue.wait_for_signal(timeout_seconds=TIMEOUT)

    queue.ack(job_id)

    assert queue.recover_inflight(limit=10) == 0
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) is None


def test_recovery_returns_an_abandoned_signal_to_the_queue(queue: JobQueue) -> None:
    ids = [uuid4() for _ in range(3)]
    for job_id in ids:
        queue.signal(job_id)
    for _ in ids:
        queue.wait_for_signal(timeout_seconds=TIMEOUT)

    assert queue.recover_inflight(limit=10) == 3
    assert queue.depth() == 3


def test_recovery_respects_its_batch_limit(queue: JobQueue) -> None:
    for _ in range(5):
        queue.signal(uuid4())
    for _ in range(5):
        queue.wait_for_signal(timeout_seconds=TIMEOUT)

    assert queue.recover_inflight(limit=2) == 2
    assert queue.recover_inflight(limit=10) == 3


def test_restore_puts_a_signal_back_where_it_was(queue: JobQueue) -> None:
    taken = uuid4()
    queue.signal(taken)
    backlog = uuid4()
    queue.signal(backlog)
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == taken

    queue.restore(taken)

    # Served next rather than behind the backlog: it was already at the front of the
    # line, and a deploy should not cost it its place.
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == taken
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == backlog


def test_restore_leaves_nothing_in_flight(queue: JobQueue) -> None:
    job_id = uuid4()
    queue.signal(job_id)
    queue.wait_for_signal(timeout_seconds=TIMEOUT)

    queue.restore(job_id)

    # Both lists would otherwise hold it, and recovery would produce a duplicate.
    assert queue.recover_inflight(limit=10) == 0
    assert queue.depth() == 1


def test_signal_first_is_taken_ahead_of_what_is_already_waiting(queue: JobQueue) -> None:
    waiting = uuid4()
    returned = uuid4()
    queue.signal(waiting)

    queue.signal_first(returned)

    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == returned
    assert queue.wait_for_signal(timeout_seconds=TIMEOUT) == waiting


def test_signal_many_pushes_every_id(queue: JobQueue) -> None:
    ids = [uuid4() for _ in range(4)]

    assert queue.signal_many(ids) == 4
    assert queue.depth() == 4


def test_signal_many_with_nothing_to_send_is_a_no_op(queue: JobQueue) -> None:
    assert queue.signal_many([]) == 0
    assert queue.depth() == 0


def test_depth_counts_only_signals_waiting_to_be_picked_up(queue: JobQueue) -> None:
    for _ in range(3):
        queue.signal(uuid4())
    queue.wait_for_signal(timeout_seconds=TIMEOUT)

    # Admission control reads this, so in-flight work must not count towards the
    # backlog a new submission would be joining.
    assert queue.depth() == 2


def test_ping_reaches_redis(queue: JobQueue) -> None:
    assert queue.ping() is True
