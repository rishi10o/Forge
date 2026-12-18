"""When each request is supposed to be sent.

The schedule is computed up front, from the target rate alone, and never consults
how the server is doing. That is the point: a generator that waits for a reply
before sending the next request stops offering load exactly when the server slows
down, so the requests that would have queued during the slow period are never sent
and never measured. The recorded p99 then describes a system under less load than
the one being reported on. That is coordinated omission, and it is why most
homegrown benchmark numbers come out optimistic.
"""

import random
from collections.abc import Iterator
from enum import StrEnum


class Arrival(StrEnum):
    FIXED = "fixed"
    POISSON = "poisson"


def schedule(
    *,
    rate_per_second: float,
    count: int,
    pattern: Arrival = Arrival.POISSON,
    rng: random.Random | None = None,
) -> Iterator[float]:
    """Offsets in seconds from the start of the run, one per request."""
    if rate_per_second <= 0:
        raise ValueError("rate_per_second must be positive")

    if pattern is Arrival.FIXED:
        yield from (index / rate_per_second for index in range(count))
        return

    # Real traffic does not arrive evenly spaced, and evenly spaced arrivals never
    # produce the bursts that fill a queue at a rate the mean does not predict. A
    # Poisson process (exponential gaps, same mean) does, which is what makes the
    # tail of the latency distribution worth reporting at all.
    generator = rng or random.Random()
    elapsed = 0.0
    for _ in range(count):
        yield elapsed
        elapsed += generator.expovariate(rate_per_second)
