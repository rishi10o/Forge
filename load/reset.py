"""Clearing state between experiments.

Without this, a run inherits whatever the previous one left behind. It is not a
small effect: an aborted run leaves its unprocessed ids in Redis, and the next
experiment's workers quietly spend their time draining that backlog instead of the
jobs being measured. The symptom is a throughput figure several times too low with
nothing in the output to explain it, which is worse than a crash.

Counting what was cleared rather than clearing silently matters: a non-zero count
means the previous run did not finish, so its numbers are suspect too.
"""

from dataclasses import dataclass

from redis import Redis
from sqlalchemy import text

from app.config import settings
from app.db import engine


@dataclass(frozen=True, slots=True)
class Cleared:
    jobs: int
    signals: int

    @property
    def dirty(self) -> bool:
        return bool(self.jobs or self.signals)

    def __str__(self) -> str:
        if not self.dirty:
            return "clean start"
        return f"cleared {self.jobs} job row(s) and {self.signals} queued signal(s)"


def reset() -> Cleared:
    """Empties the jobs table and every queue key. Returns what was there."""
    with engine.begin() as conn:
        jobs = conn.execute(text("SELECT count(*) FROM jobs")).scalar_one()
        # TRUNCATE rather than DELETE: it does not leave dead tuples for autovacuum
        # to clean up mid-benchmark, which would show up as a latency blip nobody
        # could attribute.
        conn.execute(text("TRUNCATE TABLE jobs"))

    client = Redis.from_url(settings.REDIS_URL, decode_responses=True)
    try:
        keys = (settings.QUEUE_KEY, f"{settings.QUEUE_KEY}:inflight")
        signals = sum(int(client.llen(key)) for key in keys)
        client.delete(*keys)
    finally:
        client.close()

    return Cleared(jobs=int(jobs), signals=signals)
