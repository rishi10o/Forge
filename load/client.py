"""Talking to the API, and what gets recorded about each attempt.

Latency is recorded against the time a request was due, not the time it was actually
sent. When the generator falls behind, because the event loop is busy or because
connections are queued, the delay it inflicted is part of what a client would have
experienced, and measuring from the send time deletes it. Both numbers are kept so
the run can be discarded if the generator, rather than the server, was the
bottleneck.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from time import perf_counter
from typing import Any
from uuid import UUID

from httpx import AsyncClient, HTTPError

TERMINAL = frozenset({"done", "failed"})


class Rejection(StrEnum):
    QUEUE_FULL = "queue_full"
    INVALID = "invalid"
    ERROR = "error"
    TRANSPORT = "transport"


@dataclass(frozen=True, slots=True)
class Sent:
    index: int
    due_at: float
    sent_at: float
    acked_at: float
    status_code: int
    job_id: UUID | None
    duplicate: bool
    rejection: Rejection | None

    @property
    def accepted(self) -> bool:
        return self.job_id is not None

    @property
    def service_seconds(self) -> float:
        """What the server took, from the moment the request actually left."""
        return self.acked_at - self.sent_at

    @property
    def offered_seconds(self) -> float:
        """What a client would have seen, including any delay in the generator."""
        return self.acked_at - self.due_at

    @property
    def slip_seconds(self) -> float:
        return self.sent_at - self.due_at


@dataclass(frozen=True, slots=True)
class Settled:
    job_id: UUID
    status: str
    attempts: int
    created_at: datetime
    updated_at: datetime

    @property
    def end_to_end_seconds(self) -> float:
        """Taken from the database clock, so it is free of polling jitter.

        A completion time observed by polling is only as precise as the poll
        interval, and at a 100ms interval that error is larger than the whole
        latency of a fast job.
        """
        return (self.updated_at - self.created_at).total_seconds()


async def submit(
    client: AsyncClient,
    *,
    index: int,
    due_at: float,
    job_type: str,
    payload: dict[str, Any],
    idempotency_key: str | None,
) -> Sent:
    body: dict[str, Any] = {"job_type": job_type, "payload": payload}
    if idempotency_key is not None:
        body["idempotency_key"] = idempotency_key

    sent_at = perf_counter()
    try:
        response = await client.post("/jobs", json=body)
    except HTTPError:
        # Connection refused or reset mid-run is a result, not a crash: it is what a
        # client sees when the API is overwhelmed, and discarding it would make an
        # overload look like a slowdown.
        now = perf_counter()
        return Sent(
            index=index,
            due_at=due_at,
            sent_at=sent_at,
            acked_at=now,
            status_code=0,
            job_id=None,
            duplicate=False,
            rejection=Rejection.TRANSPORT,
        )

    acked_at = perf_counter()
    job_id: UUID | None = None
    rejection: Rejection | None = None

    if response.status_code in (200, 201):
        job_id = UUID(response.json()["id"])
    elif response.status_code == 429:
        rejection = Rejection.QUEUE_FULL
    elif response.status_code == 422:
        rejection = Rejection.INVALID
    else:
        rejection = Rejection.ERROR

    return Sent(
        index=index,
        due_at=due_at,
        sent_at=sent_at,
        acked_at=acked_at,
        status_code=response.status_code,
        job_id=job_id,
        duplicate=response.status_code == 200,
        rejection=rejection,
    )


async def fetch(client: AsyncClient, job_id: UUID) -> Settled | None:
    try:
        response = await client.get(f"/jobs/{job_id}")
    except HTTPError:
        return None
    if response.status_code != 200:
        return None

    body = response.json()
    return Settled(
        job_id=job_id,
        status=body["status"],
        attempts=body["attempts"],
        created_at=datetime.fromisoformat(body["created_at"]),
        updated_at=datetime.fromisoformat(body["updated_at"]),
    )


async def scrape_counter(client: AsyncClient, metric: str) -> float:
    """Sums one counter across its label sets, from the API's own /metrics.

    Used as an independent check on the client's arithmetic: if the server says it
    settled a different number of jobs than the harness counted, one of them is
    wrong and the run should not be reported.
    """
    try:
        response = await client.get("/metrics")
    except HTTPError:
        return float("nan")
    if response.status_code != 200:
        return float("nan")

    total = 0.0
    for line in response.text.splitlines():
        if line.startswith("#") or not line.startswith(metric):
            continue
        head, _, value = line.rpartition(" ")
        # Guard against `forge_jobs_settled_total_created` and similar suffixes
        # matching the same prefix.
        if head.split("{", 1)[0].strip() != metric:
            continue
        total += float(value)
    return total
