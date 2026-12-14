import app.handlers  # noqa: F401  (populates the handler registry)
from app import logs
from app.queue import JobQueue
from worker import loop
from worker.identity import worker_id
from worker.observability import serve_metrics
from worker.shutdown import Shutdown


def main() -> int:
    logs.configure()
    shutdown = Shutdown().install()
    serve_metrics()
    with JobQueue.from_url() as queue:
        loop.run(queue, shutdown, worker_id=worker_id())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
