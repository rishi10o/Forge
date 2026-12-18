"""CLI for one run, or for a whole experiment from load/suite.py.

    uv run python -m load --rate 50 --count 1000 --job-type embed
    uv run python -m load --rate 200 --count 5000 --job-type embed --duplicate-ratio 0.5
    uv run python -m load --rate 400 --count 4000 --job-type echo --json > run.json

    uv run python -m load --suite scaling --rate 60 --count 600 --job-type embed
    uv run python -m load --suite kill --rate 40 --count 400 --job-type embed
    uv run python -m load --suite batch --rate 60 --count 600
    uv run python -m load --suite cache --rate 60 --count 600
    uv run python -m load --suite overload --rate 500 --count 2000

The suites start and stop their own workers, so nothing else should be consuming
the queue while one runs.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from load import suite
from load.arrivals import Arrival
from load.report import as_json, render
from load.runner import Plan, run
from load.workload import Workload

SUITES = ("scaling", "kill", "batch", "cache", "overload")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="load", description="Open-loop load generator.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--rate", type=float, required=True, help="Arrivals per second.")
    parser.add_argument("--count", type=int, required=True, help="Total requests to offer.")
    parser.add_argument(
        "--suite",
        choices=SUITES,
        default=None,
        help="Run a full experiment instead of a single measurement.",
    )
    parser.add_argument(
        "--worker-counts",
        default="1,2,4,8",
        help="Worker counts for the scaling curve.",
    )
    parser.add_argument(
        "--batch-sizes",
        default="1,4,8,16,32",
        help="MAX_BATCH_SIZE values for the batch sweep.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Workers for non-scaling suites.")
    parser.add_argument("--max-queue-depth", type=int, default=200)
    parser.add_argument("--out", type=Path, default=None, help="Write measurements as JSON here.")
    parser.add_argument("--job-type", default="embed")
    parser.add_argument(
        "--pattern",
        type=Arrival,
        choices=list(Arrival),
        default=Arrival.POISSON,
        help="Exponential gaps (poisson) or evenly spaced (fixed).",
    )
    parser.add_argument(
        "--duplicate-ratio",
        type=float,
        default=0.0,
        help="Share of payloads that repeat, which caps the cache hit rate.",
    )
    parser.add_argument(
        "--idempotent",
        action="store_true",
        help="Send an idempotency key with every submission.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.05)
    parser.add_argument(
        "--drain-timeout",
        type=float,
        default=120.0,
        help="How long to wait for accepted work to finish before calling it lost.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    workload = Workload(
        job_type=args.job_type,
        duplicate_ratio=args.duplicate_ratio,
        idempotent=args.idempotent,
        sleep_seconds=args.sleep_seconds,
    )

    if args.suite is not None:
        return _run_suite(args, workload)

    plan = Plan(
        rate_per_second=args.rate,
        count=args.count,
        base_url=args.base_url,
        pattern=args.pattern,
        drain_timeout_seconds=args.drain_timeout,
        seed=args.seed,
        workload=workload,
    )

    outcome = asyncio.run(run(plan))
    print(as_json(outcome) if args.json else render(outcome))

    # Non-zero when work was lost, so a kill test can be a shell one-liner rather
    # than someone reading the output and deciding.
    return 1 if outcome.lost else 0


def _run_suite(args: argparse.Namespace, workload: Workload) -> int:
    shared = {"base_url": args.base_url, "rate": args.rate, "jobs": args.count}

    match args.suite:
        case "scaling":
            measurements = asyncio.run(
                suite.scaling(
                    counts=[int(n) for n in args.worker_counts.split(",")],
                    workload=workload,
                    **shared,
                )
            )
        case "kill":
            measurements = [
                asyncio.run(suite.kill_test(worker_count=args.workers, workload=workload, **shared))
            ]
        case "batch":
            measurements = asyncio.run(
                suite.batch_sweep(
                    sizes=[int(n) for n in args.batch_sizes.split(",")],
                    worker_count=args.workers,
                    **shared,
                )
            )
        case "cache":
            measurements = asyncio.run(suite.cache_effect(worker_count=args.workers, **shared))
        case _:
            measurements = [
                asyncio.run(
                    suite.overload(
                        worker_count=args.workers,
                        max_queue_depth=args.max_queue_depth,
                        **shared,
                    )
                )
            ]

    if args.out is not None:
        suite.write(measurements, args.out)

    return 1 if any(m.outcome.lost for m in measurements) else 0


if __name__ == "__main__":
    sys.exit(main())
