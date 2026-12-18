"""Starting, stopping and killing worker processes for an experiment.

The scaling curve needs the worker count changed between runs and nothing else
changed with it, which is easier to guarantee from one process that owns them all
than from a person remembering which terminals are running what.

Each worker gets its own metrics port, and the port walk in worker/observability.py
means they sort that out among themselves.
"""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

_STARTUP_GRACE_SECONDS = 2.0
_TERM_GRACE_SECONDS = 45.0


@dataclass(slots=True)
class Pool:
    """A set of worker subprocesses, with the log files they are writing to."""

    processes: list[subprocess.Popen[bytes]] = field(default_factory=list)
    logs: list[Path] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(1 for process in self.processes if process.poll() is None)

    def kill_one(self) -> int | None:
        """SIGKILLs one worker without letting it clean up. Returns its pid.

        SIGKILL specifically, not SIGTERM: the graceful path releases the claim on
        the way out, which is the behaviour being tested elsewhere. What the
        visibility timeout exists for is the case where a worker gets no chance to
        do anything at all: a hardware failure, an OOM kill, a severed network.
        """
        for process in self.processes:
            if process.poll() is None:
                process.send_signal(signal.SIGKILL)
                return process.pid
        return None

    def terminate(self) -> None:
        for process in self.processes:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)

        deadline = time.monotonic() + _TERM_GRACE_SECONDS
        for process in self.processes:
            remaining = max(deadline - time.monotonic(), 0.1)
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                process.kill()


@contextmanager
def workers(
    count: int,
    *,
    env: Mapping[str, str] | None = None,
    log_dir: Path = Path("/tmp/forge-load"),
) -> Iterator[Pool]:
    """Runs `count` workers for the duration of the block."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pool = Pool()

    environment = dict(os.environ)
    if env:
        environment.update(env)

    try:
        for index in range(count):
            log = log_dir / f"worker-{index}.log"
            handle = log.open("wb")
            pool.processes.append(
                subprocess.Popen(
                    [sys.executable, "-m", "worker"],
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            )
            pool.logs.append(log)

        # Workers block on Redis immediately, but the model load in the embedding
        # handler is lazy and the first claim pays for it. Without a pause the first
        # seconds of every run measure model loading instead of throughput.
        time.sleep(_STARTUP_GRACE_SECONDS)
        yield pool
    finally:
        pool.terminate()
