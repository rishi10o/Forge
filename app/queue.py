"""Redis transport for job signals.

Redis carries job ids and nothing else. It exists so a worker can be woken the
instant work arrives instead of polling Postgres, and it is explicitly allowed to be
wrong: a missing signal delays a job until the recovery sweep finds it, and a
duplicate signal is discarded by the atomic claim. Postgres decides what is true.

Hence a plain list rather than Redis Streams. A consumer group would track
deliveries and acknowledgements for us, but it would also hold claim state in Redis,
giving the system two places that believe they know who owns a job.

The in-flight list holds ids for the few milliseconds between being popped and being
resolved in Postgres. A worker killed inside that window leaves its id there, so
recover_inflight moves the whole list back. It cannot tell an abandoned id from a
live one and does not need to: a re-signalled live id is just a duplicate, and
duplicates lose the claim race.
"""

from collections.abc import Iterable
from types import TracebackType
from typing import Self
from uuid import UUID

from redis import Redis

from app.config import settings

_POP_SOURCE_END = "RIGHT"
_POP_TARGET_END = "LEFT"


class JobQueue:
    def __init__(self, client: Redis, *, pending_key: str) -> None:
        self._client = client
        self._pending_key = pending_key
        self._inflight_key = f"{pending_key}:inflight"

    @classmethod
    def from_url(cls, url: str | None = None, *, pending_key: str | None = None) -> Self:
        client = Redis.from_url(url or settings.REDIS_URL, decode_responses=True)
        return cls(client, pending_key=pending_key or settings.QUEUE_KEY)

    def signal(self, job_id: UUID) -> None:
        self._client.lpush(self._pending_key, str(job_id))

    def signal_first(self, job_id: UUID) -> None:
        """Queues an id ahead of whatever is already waiting.

        `signal` appends, which is what a new submission wants. A worker handing a
        job back has an id that had already reached the front; appending would put
        it behind the whole backlog, and a deploy would add that wait to its latency.
        """
        self._client.rpush(self._pending_key, str(job_id))

    def signal_many(self, job_ids: Iterable[UUID]) -> int:
        ids = [str(job_id) for job_id in job_ids]
        if not ids:
            return 0
        self._client.lpush(self._pending_key, *ids)
        return len(ids)

    def wait_for_signal(self, *, timeout_seconds: int) -> UUID | None:
        """Blocks for a signal, returning None when the wait elapses.

        The timeout is what makes shutdown responsive: the worker returns to its loop
        every few seconds and can notice a stop flag, rather than sitting in an
        indefinite block that only a killed connection would end.
        """
        raw = self._client.blmove(
            self._pending_key,
            self._inflight_key,
            timeout_seconds,
            src=_POP_SOURCE_END,
            dest=_POP_TARGET_END,
        )
        return None if raw is None else UUID(str(raw))

    def ack(self, job_id: UUID) -> None:
        """Drops the id from the in-flight list once Postgres has decided its fate."""
        self._client.lrem(self._inflight_key, 1, str(job_id))

    def restore(self, job_id: UUID) -> None:
        """Puts a popped but unclaimed signal back, for a worker shutting down.

        Without this the id would wait for the recovery sweep, so every deploy would
        add the sweep interval to the latency of whatever was in flight.

        Pushed to the end reads are taken from, not the end signals arrive at: this
        id was already at the front of the line, and a deploy should not send it
        behind an entire backlog.
        """
        pipeline = self._client.pipeline()
        pipeline.lrem(self._inflight_key, 1, str(job_id))
        pipeline.rpush(self._pending_key, str(job_id))
        pipeline.execute()

    def recover_inflight(self, *, limit: int) -> int:
        moved = 0
        while moved < limit:
            raw = self._client.lmove(
                self._inflight_key,
                self._pending_key,
                src=_POP_SOURCE_END,
                dest=_POP_TARGET_END,
            )
            if raw is None:
                break
            moved += 1
        return moved

    def depth(self) -> int:
        """Signals waiting to be picked up.

        An approximation of pending work, not a substitute for it: the authoritative
        count is a Postgres query, and this is a list length. It runs on the submit
        path, so the cheap answer is the right one. See the reconciliation note in
        app/services/submission.py.
        """
        return int(self._client.llen(self._pending_key))

    def ping(self) -> bool:
        return bool(self._client.ping())

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
