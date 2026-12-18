"""The experiments that produce RESULTS.md.

Each one isolates a single variable and reports the thing that would invalidate it
alongside the headline number. Run them one at a time; two experiments sharing a
database are measuring each other.
"""

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from load.arrivals import Arrival
from load.pool import workers
from load.report import render
from load.reset import reset
from load.runner import Outcome, Plan, run
from load.workload import Workload

_SETTLE_BETWEEN_RUNS_SECONDS = 3.0

# Deliberately generous. A drain that gives up early reports loss the system never
# caused, and a false "work was lost" is a worse failure than a slow experiment.
_DRAIN_TIMEOUT_SECONDS = 300.0

# Importing torch and constructing the model costs ~25s per process on a CPU box,
# and it is paid lazily by whichever job arrives first. Measured cold, a run of a
# few hundred jobs is mostly model loading: the 8-worker case pays it eight times
# concurrently and looks slower than the 1-worker case, which is an artefact of
# the benchmark rather than anything about scaling.
#
# So every worker is made to load its copy before the clock starts. The arrival rate
# is deliberately low, because workers all sit blocked on the same Redis pop and a
# trickle of jobs spreads across them, where a burst is grabbed by whoever is ready.
_WARMUP_JOBS_PER_WORKER = 2
_WARMUP_RATE_PER_WORKER = 1.0
_WARMUP_TIMEOUT_SECONDS = 240.0


@dataclass(frozen=True, slots=True)
class Measurement:
    label: str
    workers: int
    outcome: Outcome
    extra: dict[str, Any]

    def row(self) -> dict[str, Any]:
        accept = self.outcome.accept_latency()
        end = self.outcome.end_to_end()
        return {
            "label": self.label,
            "workers": self.workers,
            "offered_rate": self.outcome.plan.rate_per_second,
            "achieved_rate": round(self.outcome.achieved_rate, 2),
            "makespan_s": round(self.outcome.makespan_seconds, 2),
            "accepted": len(self.outcome.accepted),
            "done": len(self.outcome.done),
            "failed": len(self.outcome.failed),
            "retried": self.outcome.retried,
            "lost": self.outcome.lost,
            "accept_p50_ms": _ms(accept.quantiles.get(0.50)),
            "accept_p99_ms": _ms(accept.quantiles.get(0.99)),
            "e2e_p50_ms": _ms(end.quantiles.get(0.50)),
            "e2e_p99_ms": _ms(end.quantiles.get(0.99)),
            "slip_p99_ms": _ms(self.outcome.schedule_slip().quantiles.get(0.99)),
            "rejections": {str(k): v for k, v in self.outcome.rejections.items()},
            **self.extra,
        }


def _ms(value: float | None) -> float | None:
    return None if value is None else round(value * 1000, 1)


def _plan(
    *,
    base_url: str,
    rate: float,
    jobs: int,
    workload: Workload,
    pattern: Arrival = Arrival.POISSON,
    drain_timeout_seconds: float = _DRAIN_TIMEOUT_SECONDS,
) -> Plan:
    """Every experiment offers load the same way, so only the varied knob is visible."""
    return Plan(
        rate_per_second=rate,
        count=jobs,
        base_url=base_url,
        workload=workload,
        pattern=pattern,
        drain_timeout_seconds=drain_timeout_seconds,
    )


async def warm_up(*, base_url: str, worker_count: int, job_type: str) -> float:
    """Gets every worker past its one-time model load. Returns seconds spent."""
    started = time.monotonic()
    print(f"reset: {reset()}")
    plan = _plan(
        base_url=base_url,
        rate=_WARMUP_RATE_PER_WORKER * worker_count,
        jobs=_WARMUP_JOBS_PER_WORKER * worker_count,
        workload=Workload(job_type=job_type),
        drain_timeout_seconds=_WARMUP_TIMEOUT_SECONDS,
    )
    outcome = await run(plan)
    elapsed = time.monotonic() - started
    print(f"warm-up: {len(outcome.done)}/{len(outcome.accepted)} in {elapsed:.1f}s")
    return elapsed


async def _measure(
    plan: Plan, *, label: str, worker_count: int, extra: dict[str, Any] | None = None
) -> Measurement:
    outcome = await run(plan)
    print(f"\n=== {label} ({worker_count} worker{'s' if worker_count != 1 else ''}) ===")
    print(render(outcome))
    return Measurement(label=label, workers=worker_count, outcome=outcome, extra=extra or {})


async def scaling(
    *,
    base_url: str,
    counts: Sequence[int],
    rate: float,
    jobs: int,
    workload: Workload,
) -> list[Measurement]:
    """Throughput against worker count, everything else held fixed.

    The offered rate stays constant across the curve on purpose. Raising it with the
    worker count would measure whether the generator can keep up, and the question
    is whether a backlog drains proportionally faster with more consumers.

    For the curve to be about the worker pool, the pool has to be the slowest part
    at every point on it, including the widest. So the rate belongs above what the
    largest pool can absorb but below what the API can accept, and the job wants a
    service time long enough that those two bounds do not collide.
    """
    results: list[Measurement] = []
    for count in counts:
        with workers(count):
            await warm_up(base_url=base_url, worker_count=count, job_type=workload.job_type)
            plan = _plan(base_url=base_url, rate=rate, jobs=jobs, workload=workload)
            results.append(
                await _measure(plan, label=f"scaling/{workload.job_type}", worker_count=count)
            )
        time.sleep(_SETTLE_BETWEEN_RUNS_SECONDS)
    return results


async def kill_test(
    *, base_url: str, worker_count: int, rate: float, jobs: int, workload: Workload
) -> Measurement:
    """Kills a worker mid-flight and checks that nothing accepted is lost.

    The kill lands during the arrival phase, so the victim is holding a claim it
    will never release. Nothing but the visibility timeout can bring that job back,
    which makes this the one test that actually exercises it end to end.
    """
    with workers(worker_count) as pool:
        await warm_up(base_url=base_url, worker_count=worker_count, job_type=workload.job_type)
        plan = _plan(base_url=base_url, rate=rate, jobs=jobs, workload=workload)
        task = asyncio.create_task(run(plan))
        await asyncio.sleep(jobs / rate / 2)
        pid = pool.kill_one()
        print(f"SIGKILLed worker pid {pid} mid-run")
        outcome = await task

    print("\n=== kill test ===")
    print(render(outcome))
    return Measurement(
        label="kill-test",
        workers=worker_count,
        outcome=outcome,
        extra={"killed_pid": pid, "survivors": worker_count - 1},
    )


async def batch_sweep(
    *, base_url: str, sizes: Sequence[int], worker_count: int, rate: float, jobs: int
) -> list[Measurement]:
    """Batch size against throughput and latency, for the batchable job type.

    Larger batches amortise one model forward pass over more inputs, so throughput
    rises, until the wait needed to fill them costs more latency than the sharing
    saves. That knee is the point of the experiment; a throughput number without the
    latency beside it would recommend an unboundedly large batch.
    """
    results: list[Measurement] = []
    for size in sizes:
        with workers(worker_count, env={"MAX_BATCH_SIZE": str(size)}):
            await warm_up(base_url=base_url, worker_count=worker_count, job_type="embed")
            plan = _plan(
                base_url=base_url, rate=rate, jobs=jobs, workload=Workload(job_type="embed")
            )
            results.append(
                await _measure(
                    plan,
                    label=f"batch/{size}",
                    worker_count=worker_count,
                    extra={"max_batch_size": size},
                )
            )
        time.sleep(_SETTLE_BETWEEN_RUNS_SECONDS)
    return results


async def cache_effect(
    *, base_url: str, worker_count: int, rate: float, jobs: int
) -> list[Measurement]:
    """Identical runs differing only in how often a payload repeats."""
    results: list[Measurement] = []
    for ratio in (0.0, 1.0):
        with workers(worker_count):
            await warm_up(base_url=base_url, worker_count=worker_count, job_type="embed")
            plan = _plan(
                base_url=base_url,
                rate=rate,
                jobs=jobs,
                workload=Workload(job_type="embed", duplicate_ratio=ratio),
            )
            results.append(
                await _measure(
                    plan,
                    label=f"cache/duplicate-{ratio:g}",
                    worker_count=worker_count,
                    extra={"duplicate_ratio": ratio},
                )
            )
        time.sleep(_SETTLE_BETWEEN_RUNS_SECONDS)
    return results


async def overload(
    *, base_url: str, worker_count: int, rate: float, jobs: int, max_queue_depth: int
) -> Measurement:
    """Offers far more than the pool can absorb, to watch the refusal path.

    The interesting outcome is not that it slows down, but that accepted work
    keeps its latency while the excess is refused quickly, rather than everything
    degrading together.
    """
    with workers(worker_count, env={"MAX_QUEUE_DEPTH": str(max_queue_depth)}):
        await warm_up(base_url=base_url, worker_count=worker_count, job_type="embed")
        # Fixed arrivals, not Poisson: a Poisson burst can trip the depth limit while
        # the mean rate is still under it, which blurs the shedding threshold.
        plan = _plan(
            base_url=base_url,
            rate=rate,
            jobs=jobs,
            workload=Workload(job_type="embed"),
            pattern=Arrival.FIXED,
        )
        return await _measure(
            plan,
            label="overload",
            worker_count=worker_count,
            extra={"max_queue_depth": max_queue_depth},
        )


def write(measurements: Sequence[Measurement], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([m.row() for m in measurements], indent=2) + "\n")
    print(f"\nwrote {len(measurements)} measurement(s) to {path}")
