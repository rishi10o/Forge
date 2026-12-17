"""Every metric declared in one place, so the names stay consistent.

Histograms, not summaries: summary quantiles are computed inside each process and
cannot be aggregated afterwards. The mean of four workers' p99s is not the fleet's
p99. Bucket counters are additive, so histogram_quantile over sum by (le) is right.

Buckets are explicit because the library defaults assume HTTP latency (5ms to 10s)
and job latency here runs from milliseconds to minutes. Anything past the last
finite bucket lands in +Inf and stops being measurable.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)

from app.config import settings

NAMESPACE = "forge"

# Re-exported so callers of registry() do not need a second prometheus_client import
# to do the only thing a registry is for.
__all__ = ["generate_latest", "registry", "timed"]

# Handler service time: sub-millisecond for echo, seconds for a large batch.
_DURATION_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

# End-to-end, so it includes queue wait. Under overload that is where the tail lives,
# and the buckets have to reach far enough out to show it.
_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 300.0)

_BATCH_SIZE_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
_BATCH_WAIT_BUCKETS = (0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25)

jobs_submitted = Counter(
    "jobs_submitted_total",
    "Jobs accepted and queued.",
    ["job_type"],
    namespace=NAMESPACE,
)

jobs_rejected = Counter(
    "jobs_rejected_total",
    "Submissions refused, by reason.",
    ["reason"],
    namespace=NAMESPACE,
)

jobs_deduplicated = Counter(
    "jobs_deduplicated_total",
    "Submissions that matched an existing idempotency key and queued nothing.",
    namespace=NAMESPACE,
)

jobs_settled = Counter(
    "jobs_settled_total",
    "Jobs whose outcome was recorded, by terminal or retry status.",
    ["job_type", "status"],
    namespace=NAMESPACE,
)

jobs_fenced = Counter(
    "jobs_fenced_total",
    "Outcomes discarded because the worker's claim token no longer owned the row.",
    ["job_type"],
    namespace=NAMESPACE,
)

jobs_recovered = Counter(
    "jobs_recovered_total",
    "Jobs put back or parked by a recovery sweep, by action.",
    ["action"],
    namespace=NAMESPACE,
)

job_duration = Histogram(
    "job_duration_seconds",
    "Wall time of one handler call, however many jobs were in the batch.",
    ["job_type"],
    buckets=_DURATION_BUCKETS,
    namespace=NAMESPACE,
)

job_latency = Histogram(
    "job_latency_seconds",
    "Submission to settlement, including queue wait and any retries.",
    ["job_type"],
    buckets=_LATENCY_BUCKETS,
    namespace=NAMESPACE,
)

batch_size = Histogram(
    "batch_size",
    "Jobs handed to a handler in one call.",
    ["job_type"],
    buckets=_BATCH_SIZE_BUCKETS,
    namespace=NAMESPACE,
)

batch_wait = Histogram(
    "batch_wait_seconds",
    "Time spent accumulating a batch before running it.",
    ["job_type"],
    buckets=_BATCH_WAIT_BUCKETS,
    namespace=NAMESPACE,
)

queue_depth = Gauge(
    "queue_depth",
    "Signals waiting to be picked up, as seen at submission time.",
    namespace=NAMESPACE,
    multiprocess_mode="livemostrecent",
)

cache_lookups = Counter(
    "cache_lookups_total",
    "Result cache lookups, by outcome.",
    ["outcome"],
    namespace=NAMESPACE,
)

cache_entries = Gauge(
    "cache_entries",
    "Entries currently held in the result cache.",
    namespace=NAMESPACE,
    multiprocess_mode="livemostrecent",
)


def registry() -> CollectorRegistry:
    """The registry a scrape should read.

    prometheus_client keeps its registry in process memory, which is fine for a
    worker but wrong for an API run with several uvicorn workers: each gets its own
    registry and a scrape hits whichever process the kernel picks, so every number
    comes back as a fraction of the truth. Setting PROMETHEUS_MULTIPROC_DIR switches
    to file-backed counters collected across processes. That directory has to be
    wiped between restarts or dead processes keep contributing.
    """
    if settings.PROMETHEUS_MULTIPROC_DIR is None:
        from prometheus_client import REGISTRY

        return REGISTRY

    Path(settings.PROMETHEUS_MULTIPROC_DIR).mkdir(parents=True, exist_ok=True)
    collected = CollectorRegistry()
    multiprocess.MultiProcessCollector(  # type: ignore[no-untyped-call]
        collected, path=settings.PROMETHEUS_MULTIPROC_DIR
    )
    return collected


@contextmanager
def timed(histogram: Histogram, *labels: str) -> Iterator[None]:
    """Records elapsed time even when the block raises.

    Dropping the observation on failure would bias the histogram towards successes,
    and failures are usually the slow ones. A timeout is the longest thing that can
    happen to a job.
    """
    started = perf_counter()
    try:
        yield
    finally:
        histogram.labels(*labels).observe(perf_counter() - started)
