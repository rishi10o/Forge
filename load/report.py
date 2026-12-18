"""Rendering a run.

Every number that could be flattering is printed next to the thing that would
invalidate it: the achieved rate next to the rate that was offered, the latency next
to the generator's own lateness, the completion count next to the server's own
counter. A benchmark that reports only its best figures is not a measurement.
"""

import json
import math
from typing import Any

from load.client import Rejection
from load.runner import Outcome
from load.stats import QUANTILES

# Past this, the generator was late often enough that the recorded latencies are
# partly its own queueing and the run should be rerun at a lower rate.
SLIP_WARNING_SECONDS = 0.05

# Past this share of submissions failing below HTTP (refused connections, resets),
# the run says more about the socket backlog than about the system. A refusal the
# server chose to send (429) is a result; one it never got to consider is not.
TRANSPORT_FAILURE_LIMIT = 0.05


def render(outcome: Outcome) -> str:
    plan = outcome.plan
    slip = outcome.schedule_slip()
    lines = [
        f"workload         {plan.workload.job_type} x{plan.count} "
        f"@ {plan.rate_per_second:g}/s ({plan.pattern})",
        f"offered          {outcome.offered_seconds:.1f}s, work spanned "
        f"{outcome.makespan_seconds:.1f}s",
        "",
        f"accepted         {len(outcome.accepted)}/{len(outcome.sent)}"
        + (f"  ({outcome.duplicates} deduplicated)" if outcome.duplicates else ""),
        f"completed        {len(outcome.done)} done, {len(outcome.failed)} failed, "
        f"{outcome.retried} needed a retry",
        f"throughput       {outcome.achieved_rate:.1f}/s achieved vs "
        f"{plan.rate_per_second:g}/s offered",
        f"api counter      {outcome.submitted_counter_delta:.0f} queued" + _counter_note(outcome),
        "",
        f"accept latency   {outcome.accept_latency()}",
        f"  server only    {outcome.service_latency()}",
        f"end to end       {outcome.end_to_end()}",
        f"generator slip   {slip}",
    ]

    if outcome.rejections:
        detail = ", ".join(f"{reason}={count}" for reason, count in outcome.rejections.items())
        lines += ["", f"rejected         {detail}"]

    lines.append("")
    lines.append(_verdict(outcome, slip_p99=slip.quantiles.get(0.99, 0.0)))
    return "\n".join(lines)


def _counter_note(outcome: Outcome) -> str:
    """Flags a mismatch between what the client counted and what the API counted.

    They can legitimately differ by the number of deduplicated submissions, which
    are accepted without queueing anything.
    """
    expected = len(outcome.accepted) - outcome.duplicates
    delta = outcome.submitted_counter_delta
    if math.isnan(delta):
        # The scrape failed, which is not a discrepancy between the two counts.
        return "  (no scrape)"
    if abs(delta - expected) < 1:
        return f"  (client counted {expected}, agrees)"
    return f"  (client counted {expected}, DISAGREES)"


def _verdict(outcome: Outcome, *, slip_p99: float) -> str:
    transport = outcome.rejections.get(Rejection.TRANSPORT, 0)

    # Checked before loss, because "no accepted job was lost" is trivially true of a
    # run that accepted nothing, and printing OK for a run that measured nothing is
    # the worst thing this tool could do.
    if not outcome.accepted:
        reason = (
            "the API was unreachable"
            if transport
            else "every submission was refused (see the rejection counts)"
        )
        return f"NO DATA: nothing was accepted, {reason}."

    if outcome.lost:
        return (
            f"INVALID: {outcome.lost} accepted job(s) never reached a terminal state. "
            "Either the drain budget was too short or work was genuinely lost."
        )

    if not outcome.done:
        return (
            f"INVALID: {len(outcome.accepted)} job(s) were accepted but none completed. "
            "Check that a worker is running and consuming the queue."
        )

    share = transport / len(outcome.sent) if outcome.sent else 0.0
    if share > TRANSPORT_FAILURE_LIMIT:
        return (
            f"INVALID: {share:.0%} of submissions never reached the API "
            f"({transport} connection failures). The offered rate is past what this "
            "host will accept, so the survivors are a biased sample: the requests "
            "that happened to get a socket."
        )
    if slip_p99 > SLIP_WARNING_SECONDS:
        # Scoped deliberately. Throughput is computed over the makespan from database
        # timestamps, so a late generator does not touch it; the latency figures are
        # measured from the intended send time, so they absorb the lateness and stop
        # being a statement about the server.
        return (
            f"THROUGHPUT ONLY: the generator ran {slip_p99 * 1000:.0f}ms late at p99, so "
            "the latency figures include its own queueing. The makespan throughput above "
            "is still valid; rerun at a lower rate to measure latency."
        )
    return "OK: no accepted job was lost, and the generator kept to its schedule."


def as_json(outcome: Outcome) -> str:
    plan = outcome.plan
    payload: dict[str, Any] = {
        "plan": {
            "job_type": plan.workload.job_type,
            "count": plan.count,
            "rate_per_second": plan.rate_per_second,
            "pattern": str(plan.pattern),
            "duplicate_ratio": plan.workload.duplicate_ratio,
            "idempotent": plan.workload.idempotent,
        },
        "accepted": len(outcome.accepted),
        "duplicates": outcome.duplicates,
        "done": len(outcome.done),
        "failed": len(outcome.failed),
        "retried": outcome.retried,
        "lost": outcome.lost,
        "achieved_rate": outcome.achieved_rate,
        "makespan_seconds": outcome.makespan_seconds,
        "submitted_counter_delta": outcome.submitted_counter_delta,
        "rejections": {str(reason): count for reason, count in outcome.rejections.items()},
        "latency_seconds": {
            name: {f"p{q * 100:g}": dist.quantiles.get(q) for q in QUANTILES}
            for name, dist in (
                ("accept", outcome.accept_latency()),
                ("end_to_end", outcome.end_to_end()),
                ("generator_slip", outcome.schedule_slip()),
            )
        },
    }
    return json.dumps(payload, indent=2)
