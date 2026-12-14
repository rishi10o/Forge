import logging
import signal
import time
from types import FrameType
from typing import Self

logger = logging.getLogger(__name__)


class Shutdown:
    """Turns SIGTERM and SIGINT into a flag the loop can check between jobs.

    The handler sets a boolean and nothing else. Handlers run between bytecodes, in
    the middle of whatever was executing, so acquiring a lock or touching a database
    connection in one can deadlock the very process it was supposed to stop cleanly.

    Two consequences worth knowing:

    * A blocking call is not interrupted. Since PEP 475 Python retries the syscall
      after the handler returns, so a worker sitting in a blocking queue read
      finishes that read first. Bounding the read (QUEUE_POP_TIMEOUT_SECONDS) is
      what makes shutdown prompt; an unbounded block would ignore the signal until
      work arrived.
    * A running handler is not interrupted either. The worker finishes the job it
      started; that is the point, since abandoning it would mean waiting out the
      visibility timeout before anyone retried it.

    The second signal is left to the default handler, so an operator who does not
    want to wait for the drain can interrupt again and get an immediate exit. That is
    survivable: the lock expires and the reaper re-drives the job.
    """

    def __init__(self) -> None:
        self._requested_at: float | None = None

    def install(self) -> Self:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._handle)
        return self

    def _handle(self, signum: int, _frame: FrameType | None) -> None:
        self._requested_at = time.monotonic()
        signal.signal(signum, signal.SIG_DFL)

    @property
    def requested(self) -> bool:
        return self._requested_at is not None

    @property
    def draining_for(self) -> float:
        if self._requested_at is None:
            return 0.0
        return time.monotonic() - self._requested_at

    def report(self, *, budget_seconds: float) -> None:
        """Logs how long the drain took, against the budget the orchestrator allows.

        Overrunning is not a bug here: it means the stop grace period is shorter
        than the work this worker takes, and the process will be killed mid-job. The
        job survives that, but it pays the visibility timeout before being retried.
        """
        elapsed = self.draining_for
        if elapsed > budget_seconds:
            logger.warning(
                "drain took %.1fs, over the %.1fs budget; raise the stop grace "
                "period or shorten the longest job",
                elapsed,
                budget_seconds,
            )
        else:
            logger.info("drained in %.1fs", elapsed)
