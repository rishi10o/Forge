"""The worker's metrics endpoint.

Workers are separate processes, so each exports its own counters on its own port and
Prometheus scrapes them individually. Aggregation happens in PromQL (`sum by
(job_type)`). Pushing to a shared endpoint instead would mean a stopping worker's
final counts were either lost or double-counted depending on the timing.

Multiprocess mode does not apply here: one process, one registry, one scrape target.
See the note in app/metrics.py for when it does.
"""

import logging

from prometheus_client import start_http_server

from app.config import settings

logger = logging.getLogger(__name__)

# In a container each replica has its own network namespace, so every worker binds
# the same port. Running several on one host for a local benchmark does not, so walk
# forward a little rather than refusing to start.
_PORT_ATTEMPTS = 16


def serve_metrics(*, port: int | None = None, attempts: int = _PORT_ATTEMPTS) -> int | None:
    """Starts the scrape endpoint on a daemon thread. Returns the port bound.

    Failure to bind is logged and tolerated: a worker that cannot export metrics is
    degraded, but one that refuses to process jobs because of it is broken.
    """
    first = settings.WORKER_METRICS_PORT if port is None else port

    for candidate in range(first, first + attempts):
        try:
            start_http_server(candidate)
        except OSError:
            continue
        logger.info("metrics on :%d", candidate)
        return candidate

    logger.warning(
        "no free port in %d-%d; running without a metrics endpoint",
        first,
        first + attempts - 1,
    )
    return None
