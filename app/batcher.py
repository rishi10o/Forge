"""Dynamic batching: a little latency for a lot of throughput.

Encoding sixteen sentences in one call is nowhere near sixteen times the work of
encoding one, since the per-call overhead and matrix setup are paid once, so
throughput climbs with batch size.

Both limits are needed. max_batch_size caps the batch, because past some size the
extra latency buys no throughput and the first job in it waits out the whole thing.
max_wait_ms caps the wait, or a quiet system would hold the first job until enough
others arrived, which may be never. Whichever fires first wins, which is what keeps
the policy from needing to be retuned: under load the size cap fires and the wait is
near zero, when idle the wait fires and the batch is small.

Batches are grown by claiming from Postgres rather than by draining Redis, since
Postgres is the authority on what is claimable. The leftover signals get popped
later by a worker that finds those jobs already claimed and drops them.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

from app import handlers, metrics
from app.config import settings
from app.db import session_scope
from app.repositories.jobs import Claim
from app.services import execution
from app.services.execution import SessionFactory

# Probes per window, rather than a configurable interval. It bounds the database
# cost of waiting at a handful of cheap queries however the window is tuned, and
# removes a knob whose correct value is entirely a function of the other two.
_PROBES_PER_WINDOW = 5


@dataclass(frozen=True, slots=True)
class Batch:
    claims: list[Claim]
    waited_seconds: float
    # True when the size limit ended the wait rather than the clock: the signal that
    # there is more demand than one batch can absorb.
    filled: bool

    @property
    def size(self) -> int:
        return len(self.claims)


def collect(
    first: Claim,
    *,
    worker_id: str,
    max_batch_size: int | None = None,
    max_wait_ms: int | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    sessions: SessionFactory = session_scope,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
) -> Batch:
    """Grows `first` into a batch of same-type claims.

    Same type only: a batch is one call to one handler, so mixing types would mean
    the handler received payloads it has no contract for.

    `should_stop` is checked between probes so a worker asked to shut down does not
    sit out the rest of the window. Whatever is already claimed still gets run; it
    is owned, and finishing is cheaper than handing it back.
    """
    size = settings.MAX_BATCH_SIZE if max_batch_size is None else max_batch_size
    window_ms = settings.MAX_WAIT_MS if max_wait_ms is None else max_wait_ms

    spec = handlers.get(first.job_type)
    if not spec.batchable or size <= 1:
        return Batch(claims=[first], waited_seconds=0.0, filled=False)

    claims = [first]
    started = clock()
    deadline = started + window_ms / 1000
    interval = (window_ms / 1000) / _PROBES_PER_WINDOW

    while len(claims) < size:
        claims.extend(
            execution.claim_batch(
                worker_id=worker_id,
                limit=size - len(claims),
                job_type=first.job_type,
                sessions=sessions,
            )
        )
        if len(claims) >= size or should_stop():
            break

        remaining = deadline - clock()
        if remaining <= 0:
            break
        # Never overshoot the deadline: the window is a latency budget, and sleeping
        # past it would spend more of it than was promised.
        pause(min(interval, remaining))

    waited = clock() - started
    metrics.batch_wait.labels(first.job_type).observe(waited)
    return Batch(claims=claims, waited_seconds=waited, filled=len(claims) >= size)
