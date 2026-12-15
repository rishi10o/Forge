"""Recovery loop, run as its own process.

Separate from the workers so the consumer loop stays a pure consumer, and so the
sweep interval does not depend on how busy a worker happens to be. Running more than
one is safe, since the reap takes row locks with SKIP LOCKED and the re-signalling
is idempotent, but one is enough.
"""

import logging
import time

from app import logs
from app.config import settings
from app.queue import JobQueue
from app.services import recovery
from worker.observability import serve_metrics
from worker.shutdown import Shutdown

logger = logging.getLogger(__name__)


def run(queue: JobQueue, shutdown: Shutdown) -> None:
    logger.info(
        "reaper started: visibility timeout %.0fs, sweeping pending older than %.0fs every %.0fs",
        settings.VISIBILITY_TIMEOUT_SECONDS,
        settings.PENDING_SWEEP_AFTER_SECONDS,
        settings.RECOVERY_INTERVAL_SECONDS,
    )
    while not shutdown.requested:
        try:
            recovery.sweep(queue)
        except Exception:
            # The reaper is the thing that recovers from failure; it cannot be the
            # thing that dies of it. A transient database blip must not leave the
            # system with no recovery path until someone restarts a container.
            logger.exception("recovery sweep failed; retrying next interval")

        _sleep_until_next_sweep(shutdown)

    logger.info("reaper stopped")


def _sleep_until_next_sweep(shutdown: Shutdown) -> None:
    """Sleeps in short slices so a stop signal is noticed promptly.

    One long sleep would delay shutdown by up to a whole interval, because the signal
    handler only sets a flag and the interrupted sleep resumes.
    """
    deadline = time.monotonic() + settings.RECOVERY_INTERVAL_SECONDS
    while not shutdown.requested and time.monotonic() < deadline:
        time.sleep(min(0.5, deadline - time.monotonic()))


def main() -> int:
    logs.configure()
    shutdown = Shutdown().install()
    # Its own port: the recovery counters are the ones that tell you whether workers
    # are crashing, so losing them with a worker would hide exactly the wrong thing.
    serve_metrics(port=settings.WORKER_METRICS_PORT + 100)
    with JobQueue.from_url() as queue:
        run(queue, shutdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
