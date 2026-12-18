"""Running one experiment: offer load at a fixed rate, then wait for it to drain.

Arrival and completion are separate phases on purpose. Polling job status while the
run is in progress would add request load of its own to the system being measured,
and the completion timestamps are read from the database clock afterwards anyway.
"""

import asyncio
import random
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from uuid import UUID

from httpx import AsyncClient, Limits

from load.arrivals import Arrival, schedule
from load.client import TERMINAL, Rejection, Sent, Settled, fetch, scrape_counter, submit
from load.stats import Distribution
from load.workload import Workload

# Deliberately a metric the API itself owns. Settlement is counted in the worker
# processes, each with its own registry on its own port, so asking the API how many
# jobs finished returns zero however healthy the run was, and a cross-check that is
# always wrong is worse than none.
SUBMITTED_METRIC = "forge_jobs_submitted_total"

# Enough sockets that the limit never becomes the thing that throttles arrivals,
# but not unbounded: the harness hitting its own file-descriptor ceiling mid-run
# would look exactly like the server refusing connections.
_MAX_CONNECTIONS = 512
_POLL_CONCURRENCY = 32
_POLL_INTERVAL_SECONDS = 0.25


@dataclass(frozen=True, slots=True)
class Plan:
    rate_per_second: float
    count: int
    workload: Workload
    base_url: str = "http://localhost:8000"
    pattern: Arrival = Arrival.POISSON
    drain_timeout_seconds: float = 120.0
    seed: int = 1


@dataclass(slots=True)
class Outcome:
    plan: Plan
    sent: list[Sent] = field(default_factory=list)
    settled: list[Settled] = field(default_factory=list)
    offered_seconds: float = 0.0
    drained_seconds: float = 0.0
    submitted_counter_delta: float = 0.0
    missing: list[UUID] = field(default_factory=list)

    @property
    def accepted(self) -> list[Sent]:
        return [record for record in self.sent if record.accepted]

    @property
    def rejections(self) -> dict[Rejection, int]:
        counts: dict[Rejection, int] = {}
        for record in self.sent:
            if record.rejection is not None:
                counts[record.rejection] = counts.get(record.rejection, 0) + 1
        return counts

    @property
    def duplicates(self) -> int:
        return sum(1 for record in self.sent if record.duplicate)

    @property
    def done(self) -> list[Settled]:
        return [record for record in self.settled if record.status == "done"]

    @property
    def failed(self) -> list[Settled]:
        return [record for record in self.settled if record.status == "failed"]

    @property
    def retried(self) -> int:
        return sum(1 for record in self.settled if record.attempts > 1)

    @property
    def makespan_seconds(self) -> float:
        """First submission to last completion, both from the database clock.

        Not wall time around the run: the drain phase is the harness polling, and
        polling 200 jobs takes long enough that including it would report the
        harness's own speed as the system's throughput.
        """
        if not self.done:
            return 0.0
        first = min(record.created_at for record in self.done)
        last = max(record.updated_at for record in self.done)
        return max((last - first).total_seconds(), 1e-9)

    @property
    def achieved_rate(self) -> float:
        """Completions per second across the makespan.

        Measured over the span the work actually occupied, so a pool that could not
        keep up shows up as a makespan longer than the arrival window rather than as
        the offered rate handed back unchanged.
        """
        return len(self.done) / self.makespan_seconds if self.done else 0.0

    @property
    def lost(self) -> int:
        """Accepted jobs that never reached a terminal state. Must be zero."""
        return len(self.missing) + sum(
            1 for record in self.settled if record.status not in TERMINAL
        )

    def accept_latency(self) -> Distribution:
        return Distribution.of([record.offered_seconds for record in self.sent])

    def service_latency(self) -> Distribution:
        return Distribution.of([record.service_seconds for record in self.sent])

    def schedule_slip(self) -> Distribution:
        return Distribution.of([record.slip_seconds for record in self.sent])

    def end_to_end(self) -> Distribution:
        return Distribution.of([record.end_to_end_seconds for record in self.done])


async def run(plan: Plan) -> Outcome:
    outcome = Outcome(plan=plan)
    rng = random.Random(plan.seed)
    payloads = list(plan.workload.payloads(count=plan.count, rng=rng))
    due_offsets = list(
        schedule(
            rate_per_second=plan.rate_per_second,
            count=plan.count,
            pattern=plan.pattern,
            rng=rng,
        )
    )

    limits = Limits(max_connections=_MAX_CONNECTIONS, max_keepalive_connections=_MAX_CONNECTIONS)
    async with AsyncClient(base_url=plan.base_url, limits=limits, timeout=30.0) as client:
        before = await scrape_counter(client, SUBMITTED_METRIC)

        started = perf_counter()
        sent = await _offer(client, plan, payloads, due_offsets, started)
        outcome.sent = sent
        outcome.offered_seconds = perf_counter() - started

        drain_started = perf_counter()
        outcome.settled, outcome.missing = await _drain(client, plan, sent)
        outcome.drained_seconds = perf_counter() - drain_started

        after = await scrape_counter(client, SUBMITTED_METRIC)
        outcome.submitted_counter_delta = after - before

    return outcome


async def _offer(
    client: AsyncClient,
    plan: Plan,
    payloads: list[dict[str, Any]],
    due_offsets: list[float],
    started: float,
) -> list[Sent]:
    """Fires each request at its scheduled time regardless of outstanding replies."""
    tasks: list[asyncio.Task[Sent]] = []

    async with asyncio.TaskGroup() as group:
        for index, (offset, payload) in enumerate(zip(due_offsets, payloads, strict=True)):
            due_at = started + offset
            delay = due_at - perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            # No sleep when already late, and no skipping: the request goes out
            # immediately and its lateness is recorded. Skipping late requests would
            # reduce the offered load precisely when the server is struggling, which
            # is the mistake this whole design exists to avoid.

            tasks.append(
                group.create_task(
                    submit(
                        client,
                        index=index,
                        due_at=due_at,
                        job_type=plan.workload.job_type,
                        payload=payload,
                        idempotency_key=plan.workload.key_for(index),
                    )
                )
            )

    return [task.result() for task in tasks]


async def _drain(
    client: AsyncClient, plan: Plan, sent: list[Sent]
) -> tuple[list[Settled], list[UUID]]:
    """Polls accepted jobs until every one is terminal, or the budget runs out.

    Distinct ids only: with idempotency keys on, several submissions map to one job,
    and counting it twice would invent completions that never happened.
    """
    outstanding = {record.job_id for record in sent if record.job_id is not None}
    finished: dict[UUID, Settled] = {}
    deadline = perf_counter() + plan.drain_timeout_seconds
    semaphore = asyncio.Semaphore(_POLL_CONCURRENCY)

    async def look(job_id: UUID) -> tuple[UUID, Settled | None]:
        async with semaphore:
            return job_id, await fetch(client, job_id)

    while outstanding and perf_counter() < deadline:
        results = await asyncio.gather(*(look(job_id) for job_id in outstanding))
        for job_id, settled in results:
            if settled is not None and settled.status in TERMINAL:
                finished[job_id] = settled

        outstanding -= finished.keys()
        if outstanding:
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)

    return list(finished.values()), sorted(outstanding)
