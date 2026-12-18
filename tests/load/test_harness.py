"""The harness itself, since a benchmark tool that is wrong is worse than none.

The properties under test are the ones that make the numbers trustworthy: that the
schedule does not depend on responses, that a late request's lateness is counted
against it, and that percentiles come from samples that actually occurred.
"""

import random
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from load.arrivals import Arrival, schedule
from load.client import Rejection, Sent, Settled
from load.report import SLIP_WARNING_SECONDS, render
from load.runner import Outcome, Plan
from load.stats import Distribution, percentile
from load.workload import _CORPUS, Workload


def _sent(
    index: int,
    *,
    due_at: float,
    sent_at: float,
    acked_at: float,
    accepted: bool = True,
) -> Sent:
    return Sent(
        index=index,
        due_at=due_at,
        sent_at=sent_at,
        acked_at=acked_at,
        status_code=201 if accepted else 429,
        job_id=uuid4() if accepted else None,
        duplicate=False,
        rejection=None if accepted else Rejection.QUEUE_FULL,
    )


def _settled(*, status: str = "done", seconds: float = 1.0, attempts: int = 1) -> Settled:
    created = datetime(2026, 1, 1, tzinfo=UTC)
    return Settled(
        job_id=uuid4(),
        status=status,
        attempts=attempts,
        created_at=created,
        updated_at=created + timedelta(seconds=seconds),
    )


def _outcome(**kwargs: object) -> Outcome:
    plan = Plan(rate_per_second=10, count=1, workload=Workload(job_type="echo"))
    return Outcome(plan=plan, **kwargs)  # type: ignore[arg-type]


class TestSchedule:
    def test_fixed_arrivals_are_evenly_spaced(self) -> None:
        offsets = list(schedule(rate_per_second=4, count=5, pattern=Arrival.FIXED))

        assert offsets == [0.0, 0.25, 0.5, 0.75, 1.0]

    def test_poisson_arrivals_average_out_to_the_target_rate(self) -> None:
        count = 20_000
        offsets = list(
            schedule(
                rate_per_second=100,
                count=count,
                pattern=Arrival.POISSON,
                rng=random.Random(7),
            )
        )

        achieved = count / offsets[-1]
        assert 95 < achieved < 105

    def test_poisson_arrivals_are_not_evenly_spaced(self) -> None:
        # The point of exponential gaps is the bursts; evenly spaced arrivals never
        # produce the queueing that the tail latency is measuring.
        offsets = list(
            schedule(rate_per_second=50, count=500, pattern=Arrival.POISSON, rng=random.Random(3))
        )
        gaps = [b - a for a, b in zip(offsets, offsets[1:], strict=False)]

        assert max(gaps) > 4 * (sum(gaps) / len(gaps))

    def test_the_schedule_is_fully_determined_before_any_request_is_sent(self) -> None:
        """This is the open-loop property, stated as a test.

        The generator is an iterator over time offsets computed from the rate alone.
        It has no reference to a client, a response or a latency, so there is no way
        for a slow server to reduce the load being offered, which is exactly how
        closed-loop generators produce optimistic tail latencies.
        """
        offsets = list(schedule(rate_per_second=10, count=100, pattern=Arrival.FIXED))

        assert offsets == list(schedule(rate_per_second=10, count=100, pattern=Arrival.FIXED))

    def test_a_non_positive_rate_is_refused(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            list(schedule(rate_per_second=0, count=1))


class TestLatencyAccounting:
    def test_lateness_of_the_generator_is_charged_to_the_request(self) -> None:
        # Due at 0, went out at 2 (generator was busy), replied at 2.1. A client
        # that wanted it at 0 waited 2.1s, not 0.1s.
        record = _sent(0, due_at=0.0, sent_at=2.0, acked_at=2.1)

        assert record.offered_seconds == pytest.approx(2.1)
        assert record.service_seconds == pytest.approx(0.1)
        assert record.slip_seconds == pytest.approx(2.0)

    def test_accept_latency_is_the_offered_number(self) -> None:
        outcome = _outcome(sent=[_sent(0, due_at=0.0, sent_at=1.0, acked_at=1.5)])

        assert outcome.accept_latency().quantiles[0.5] == pytest.approx(1.5)
        assert outcome.service_latency().quantiles[0.5] == pytest.approx(0.5)

    def test_end_to_end_uses_database_timestamps(self) -> None:
        outcome = _outcome(settled=[_settled(seconds=3.5)])

        # Not a polling observation: the poll interval is coarser than a fast job.
        assert outcome.end_to_end().quantiles[0.5] == pytest.approx(3.5)

    def test_rejected_submissions_still_count_towards_accept_latency(self) -> None:
        outcome = _outcome(
            sent=[
                _sent(0, due_at=0.0, sent_at=0.0, acked_at=0.01, accepted=False),
                _sent(1, due_at=0.1, sent_at=0.1, acked_at=2.0),
            ]
        )

        # A 429 is a reply a client received. Excluding refusals would make an
        # overloaded system look fast, because shedding is the fastest path there is.
        assert outcome.accept_latency().count == 2


class TestThroughput:
    def test_throughput_is_measured_over_the_makespan(self) -> None:
        created = datetime(2026, 1, 1, tzinfo=UTC)
        settled = [
            Settled(
                job_id=uuid4(),
                status="done",
                attempts=1,
                created_at=created + timedelta(seconds=index * 0.1),
                updated_at=created + timedelta(seconds=index * 0.1 + 0.05),
            )
            for index in range(100)
        ]

        # Work spanned 9.95s of database time. The harness spent another 30s polling
        # afterwards, which says nothing about the system and must not be counted.
        outcome = _outcome(settled=settled, offered_seconds=10.0, drained_seconds=30.0)

        assert outcome.makespan_seconds == pytest.approx(9.95)
        assert outcome.achieved_rate == pytest.approx(100 / 9.95)

    def test_only_completed_work_counts(self) -> None:
        outcome = _outcome(
            settled=[_settled(seconds=1.0), _settled(status="failed", seconds=1.0)],
            offered_seconds=1.0,
        )

        # A dead-lettered job consumed capacity but produced no result.
        assert len(outcome.done) == 1

    def test_a_run_that_completed_nothing_does_not_divide_by_zero(self) -> None:
        outcome = _outcome(offered_seconds=1.0)

        assert outcome.achieved_rate == 0.0


class TestLossDetection:
    def test_an_accepted_job_that_never_settles_is_loss(self) -> None:
        accepted = [_sent(i, due_at=0.0, sent_at=0.0, acked_at=0.01) for i in range(2)]
        outcome = _outcome(
            sent=accepted,
            missing=[record.job_id for record in accepted if record.job_id],
            offered_seconds=1.0,
        )

        assert outcome.lost == 2
        assert "INVALID" in render(outcome)

    def test_a_non_terminal_status_is_loss(self) -> None:
        outcome = _outcome(
            sent=[_sent(0, due_at=0.0, sent_at=0.0, acked_at=0.01)],
            settled=[_settled(status="processing")],
            offered_seconds=1.0,
        )

        assert outcome.lost == 1

    def test_a_clean_run_reports_no_loss(self) -> None:
        outcome = _outcome(
            sent=[_sent(0, due_at=0.0, sent_at=0.0, acked_at=0.01)],
            settled=[_settled()],
            offered_seconds=1.0,
        )

        assert outcome.lost == 0
        assert "OK" in render(outcome)


class TestVerdict:
    def test_a_run_that_accepted_nothing_reports_no_data(self) -> None:
        refused = [
            Sent(
                index=i,
                due_at=0.0,
                sent_at=0.0,
                acked_at=0.01,
                status_code=0,
                job_id=None,
                duplicate=False,
                rejection=Rejection.TRANSPORT,
            )
            for i in range(10)
        ]
        outcome = _outcome(sent=refused, offered_seconds=1.0)

        # "No accepted job was lost" is trivially true when nothing was accepted, so
        # the loss check alone would sign off on a run against a dead API.
        report = render(outcome)
        assert "NO DATA" in report
        assert "unreachable" in report

    def test_accepted_but_never_completed_is_invalid(self) -> None:
        outcome = _outcome(
            sent=[_sent(0, due_at=0.0, sent_at=0.0, acked_at=0.01)],
            settled=[],
            missing=[],
            offered_seconds=1.0,
        )

        # Nothing outstanding and nothing done means the drain loop never saw the
        # job at all, usually because no worker was running. Not a throughput of zero.
        assert "INVALID" in render(outcome)

    def test_a_late_generator_invalidates_the_run(self) -> None:
        slip = SLIP_WARNING_SECONDS * 4
        outcome = _outcome(
            sent=[_sent(i, due_at=0.0, sent_at=slip, acked_at=slip + 0.01) for i in range(10)],
            settled=[_settled() for _ in range(10)],
            offered_seconds=1.0,
        )

        # The harness saturating before the server is the most common way a load
        # test lies, so it says so, but scoped to latency, since throughput comes
        # from database timestamps that the generator's lateness cannot reach.
        report = render(outcome)
        assert "THROUGHPUT ONLY" in report
        assert "latency" in report

    def test_widespread_connection_failure_invalidates_the_run(self) -> None:
        ok = [_sent(i, due_at=0.0, sent_at=0.0, acked_at=0.01) for i in range(50)]
        refused = [
            Sent(
                index=100 + i,
                due_at=0.0,
                sent_at=0.0,
                acked_at=0.01,
                status_code=0,
                job_id=None,
                duplicate=False,
                rejection=Rejection.TRANSPORT,
            )
            for i in range(50)
        ]
        outcome = _outcome(
            sent=ok + refused,
            settled=[_settled() for _ in range(50)],
            offered_seconds=1.0,
        )

        # The 50 that got through are not a random sample of the 100 offered; they
        # are the ones that won a socket. Reporting their latency as the system's
        # would be survivorship bias with a percentile attached.
        assert "INVALID" in render(outcome)

    def test_a_few_connection_failures_are_tolerated(self) -> None:
        ok = [_sent(i, due_at=0.0, sent_at=0.0, acked_at=0.01) for i in range(99)]
        refused = [
            Sent(
                index=999,
                due_at=0.0,
                sent_at=0.0,
                acked_at=0.01,
                status_code=0,
                job_id=None,
                duplicate=False,
                rejection=Rejection.TRANSPORT,
            )
        ]
        outcome = _outcome(
            sent=ok + refused,
            settled=[_settled() for _ in range(99)],
            offered_seconds=1.0,
        )

        assert "OK" in render(outcome)

    def test_loss_outranks_a_late_generator(self) -> None:
        slip = SLIP_WARNING_SECONDS * 4
        late = _sent(0, due_at=0.0, sent_at=slip, acked_at=slip + 0.01)
        outcome = _outcome(sent=[late], missing=[late.job_id] if late.job_id else [])

        assert "INVALID" in render(outcome)


class TestPercentiles:
    def test_a_percentile_is_a_value_that_occurred(self) -> None:
        samples = [float(n) for n in range(1, 101)]

        # Nearest-rank, not interpolated: a latency distribution is heavy-tailed and
        # an interpolated p99 reports a duration no request experienced.
        assert percentile(samples, 0.99) in samples
        assert percentile(samples, 0.50) in samples

    def test_the_maximum_is_reachable(self) -> None:
        samples = [1.0, 2.0, 3.0]

        assert percentile(samples, 1.0) == 3.0

    def test_an_empty_sample_set_is_not_an_error(self) -> None:
        distribution = Distribution.of([])

        # A run that accepted nothing should report "no samples", not divide by zero.
        assert distribution.count == 0
        assert str(distribution) == "no samples"


class TestWorkload:
    def test_duplicate_and_unique_payloads_are_the_same_length(self) -> None:
        unique = Workload(job_type="embed", duplicate_ratio=0.0)
        repeated = Workload(job_type="embed", duplicate_ratio=1.0)

        fresh = [len(p["text"]) for p in unique.payloads(count=64, rng=random.Random(1))]
        same = [len(p["text"]) for p in repeated.payloads(count=64, rng=random.Random(1))]

        # The cache experiment is two runs differing only in duplicate ratio. The
        # model's cost scales with input length, so if duplicates were shorter the
        # cached run would be faster partly for a reason that is not the cache.
        assert sorted(fresh) == sorted(same)

    def test_raising_the_duplicate_ratio_reduces_distinct_texts(self) -> None:
        unique = Workload(job_type="embed", duplicate_ratio=0.0)
        repeated = Workload(job_type="embed", duplicate_ratio=1.0)

        fresh = {p["text"] for p in unique.payloads(count=64, rng=random.Random(1))}
        same = {p["text"] for p in repeated.payloads(count=64, rng=random.Random(1))}

        assert len(fresh) == 64
        assert len(same) <= len(_CORPUS)

    def test_the_repeated_set_is_stable_across_runs(self) -> None:
        workload = Workload(job_type="embed", duplicate_ratio=1.0)

        # Two runs of the cache experiment have to warm the cache with the same
        # texts, or the second run's hit rate measures the corpus rather than
        # the cache.
        first = {p["text"] for p in workload.payloads(count=32, rng=random.Random(5))}
        second = {p["text"] for p in workload.payloads(count=32, rng=random.Random(9))}

        assert first == second

    def test_keys_are_only_sent_when_asked_for(self) -> None:
        assert Workload(job_type="echo").key_for(3) is None
        assert Workload(job_type="echo", idempotent=True).key_for(3) == "load-3"
