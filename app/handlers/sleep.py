import time
from collections.abc import Mapping
from typing import Any

from app.handlers.base import HandlerRequest, InvalidPayloadError, JobResult, per_item
from app.handlers.registry import register

DEFAULT_SLEEP_SECONDS = 0.1
MAX_SLEEP_SECONDS = 30.0


def validate(payload: Mapping[str, Any]) -> None:
    _seconds_of(payload)


def _seconds_of(payload: Mapping[str, Any]) -> float:
    raw = payload.get("seconds", DEFAULT_SLEEP_SECONDS)
    try:
        seconds = float(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidPayloadError(f"'seconds' must be a number, got {raw!r}") from exc

    if not 0 <= seconds <= MAX_SLEEP_SECONDS:
        raise InvalidPayloadError(
            f"'seconds' must be between 0 and {MAX_SLEEP_SECONDS}, got {seconds}"
        )
    return seconds


@per_item
def sleep(request: HandlerRequest) -> JobResult:
    """Occupies a worker for a fixed duration.

    Exists to make the pipeline measurable without the model loaded: it gives the
    benchmarks a job with a known, tunable service time, which is what turns the
    scaling curve into something you can predict and then check.
    """
    seconds = _seconds_of(request.payload)

    # Deliberately blocking. The worker is a thread-free process whose whole job is
    # to be busy for the duration of one unit of work.
    time.sleep(seconds)
    return {"slept_for": seconds}


register("sleep", sleep, validate=validate)
