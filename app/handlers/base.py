from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any, Protocol
from uuid import UUID

JobResult = dict[str, Any]


@dataclass(frozen=True, slots=True)
class HandlerRequest:
    job_id: UUID
    payload: Mapping[str, Any]


class Handler(Protocol):
    """Handlers always take a sequence, even when it holds one job.

    A uniform shape means the engine never branches on whether a type supports
    batching: the serving layer decides how many jobs to hand over, and the
    handler's signature does not change either way.
    """

    def __call__(self, requests: Sequence[HandlerRequest]) -> Sequence[JobResult]: ...


class Validator(Protocol):
    """Checks a payload at submission time, before it is ever queued.

    Optional, and only worth writing for a type that can be handed something it
    cannot use. The client learns immediately instead of discovering a dead-lettered
    job later, and a batchable type cannot be poisoned: a handler failure fails the
    whole batch, so one malformed payload reaching a batch of sixteen would
    dead-letter fifteen healthy jobs.
    """

    def __call__(self, payload: Mapping[str, Any]) -> None: ...


@dataclass(frozen=True, slots=True)
class HandlerSpec:
    job_type: str
    run: Handler
    # Whether it is worth holding jobs of this type back to accumulate a batch.
    # True buys throughput at the cost of up to MAX_WAIT_MS of added latency, which
    # only pays off when the handler does less work per item on larger inputs.
    batchable: bool
    validate: Validator | None = None


class HandlerError(Exception):
    """A handler failure. Retried with backoff until the attempt budget runs out."""


class PermanentError(HandlerError):
    """A failure that cannot succeed on a retry, so it is dead-lettered at once.

    The distinction matters: a malformed payload fails identically every time, and
    retrying it three times only delays the signal that it is broken while occupying
    capacity that working jobs need.
    """


class InvalidPayloadError(PermanentError):
    """The payload is not something this job type can process.

    A PermanentError, so a job that somehow reached a worker unvalidated (enqueued
    before a schema tightened, say) is dead-lettered rather than retried. The
    submission path catches it separately and answers 422.
    """


def per_item(fn: Callable[[HandlerRequest], JobResult]) -> Handler:
    """Lifts a single-job function into the batch contract."""

    @wraps(fn)
    def run(requests: Sequence[HandlerRequest]) -> Sequence[JobResult]:
        return [fn(request) for request in requests]

    return run
