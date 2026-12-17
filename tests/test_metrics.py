"""Instrumentation.

Mostly about shape rather than values: the counters are asserted where a wrong one
would be invisible in production (a rejection counted as a submission, say), and the
histogram configuration is asserted because a badly bucketed histogram produces a
confident, wrong percentile.
"""

import pytest
from prometheus_client import Histogram
from prometheus_client.parser import text_string_to_metric_families

from app import metrics
from app.config import settings


def _families() -> dict[str, list[float]]:
    exposition = metrics.generate_latest(metrics.registry()).decode()
    return {
        family.name: [sample.value for sample in family.samples]
        for family in text_string_to_metric_families(exposition)
    }


def test_every_metric_is_namespaced() -> None:
    names = _families()

    # A shared Prometheus sees metrics from everything; an un-prefixed `queue_depth`
    # would collide with any other service that had one.
    assert [name for name in names if name.startswith("forge_")]
    assert all(
        name.startswith("forge_") for name in names if not name.startswith(("python_", "process_"))
    )


def test_latency_is_a_histogram_not_a_summary() -> None:
    # A summary's quantiles are computed per process and cannot be aggregated: the
    # mean of four workers' p99s is not the fleet p99, and no arithmetic recovers it.
    # The headline number of this project is a p99 across a pool.
    assert isinstance(metrics.job_latency, Histogram)
    assert isinstance(metrics.job_duration, Histogram)


def test_latency_buckets_reach_past_the_worst_case() -> None:
    buckets = metrics._LATENCY_BUCKETS

    # Everything beyond the last finite bucket lands in +Inf, where it says only
    # "big". Under overload the queue wait is the tail, so the range has to cover it.
    assert buckets[0] <= 0.01
    assert buckets[-1] >= settings.VISIBILITY_TIMEOUT_SECONDS
    assert list(buckets) == sorted(buckets)


def test_duration_buckets_start_below_a_millisecond() -> None:
    # echo finishes in microseconds. Buckets starting at 5ms would report every fast
    # handler as "somewhere under 5ms", which is the whole range that matters.
    assert metrics._DURATION_BUCKETS[0] <= 0.001


def test_rejections_are_labelled_by_reason() -> None:
    metrics.jobs_rejected.labels("queue_full").inc()
    metrics.jobs_rejected.labels("invalid_payload").inc()

    exposition = metrics.generate_latest(metrics.registry()).decode()

    # Shedding because the queue is full and refusing a malformed payload are
    # different problems with different fixes; one counter for both hides that.
    assert 'reason="queue_full"' in exposition
    assert 'reason="invalid_payload"' in exposition


def test_a_timed_block_is_recorded_even_when_it_raises() -> None:
    histogram = Histogram("test_timed_failures", "", ["kind"], registry=None)

    with pytest.raises(RuntimeError), metrics.timed(histogram, "boom"):
        raise RuntimeError("boom")

    samples = {
        sample.name: sample.value for metric in histogram.collect() for sample in metric.samples
    }
    # Failures are usually the slow ones (a timeout is the longest thing that can
    # happen to a job), so dropping them would bias the histogram towards successes.
    assert samples["test_timed_failures_count"] == 1.0


def test_single_process_mode_uses_the_default_registry() -> None:
    from prometheus_client import REGISTRY

    assert settings.PROMETHEUS_MULTIPROC_DIR is None
    assert metrics.registry() is REGISTRY


def test_multiprocess_mode_collects_across_processes(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without this, an API on several uvicorn workers reports a random fraction.

    Each process would keep its own registry and a scrape would land on whichever
    one the kernel picked.
    """
    monkeypatch.setattr(settings, "PROMETHEUS_MULTIPROC_DIR", str(tmp_path))

    collected = metrics.registry()

    from prometheus_client import REGISTRY

    assert collected is not REGISTRY
