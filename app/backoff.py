from random import Random

from app.config import settings

_default_rng = Random()


def delay_seconds(
    attempts: int,
    *,
    base: float | None = None,
    maximum: float | None = None,
    rng: Random | None = None,
) -> float:
    """How long a job that has failed `attempts` times should wait before retrying.

    Exponential, so a dependency that is down is probed less and less often instead
    of being hammered by the whole pool. Capped, so the delay cannot grow past
    anything useful.

    The jitter is the part that is easy to leave out and expensive to skip. Jobs
    that fail together normally fail for one shared reason, so without it they all
    compute the same delay and come back in one synchronised wave, re-breaking
    whatever was recovering. Half the window is fixed and half random, which spreads
    the retries while still guaranteeing a floor; jittering the whole window would
    allow a delay of nearly zero.
    """
    base = settings.RETRY_BACKOFF_BASE_SECONDS if base is None else base
    maximum = settings.RETRY_BACKOFF_MAX_SECONDS if maximum is None else maximum
    generator = _default_rng if rng is None else rng

    window: float = min(base * 2 ** max(attempts - 1, 0), maximum)
    return window / 2 + generator.uniform(0.0, window / 2)
