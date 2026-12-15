from random import Random

from app import backoff

BASE = 2.0
MAXIMUM = 60.0


def _delay(attempts: int, seed: int = 0) -> float:
    return backoff.delay_seconds(attempts, base=BASE, maximum=MAXIMUM, rng=Random(seed))


def test_delay_grows_with_each_attempt() -> None:
    delays = [_delay(attempts) for attempts in range(1, 5)]

    assert delays == sorted(delays)
    assert delays[-1] > delays[0]


def test_delay_never_exceeds_the_cap() -> None:
    # Unbounded doubling reaches delays measured in days, which is not backoff.
    assert all(_delay(attempts) <= MAXIMUM for attempts in range(1, 40))


def test_delay_keeps_a_floor() -> None:
    """Jitter must not be able to cancel the backoff it was added to.

    Full jitter, uniform(0, window), can return nearly zero, which sends the job
    straight back at the dependency that just rejected it.
    """
    windows = {1: BASE, 2: BASE * 2, 3: BASE * 4}
    for attempts, window in windows.items():
        assert all(_delay(attempts, seed) >= window / 2 for seed in range(50))


def test_jitter_spreads_jobs_that_failed_together() -> None:
    """Identical inputs must not produce identical delays.

    Jobs fail together because one shared dependency broke. Without jitter they all
    compute the same delay and return in one synchronised wave.
    """
    delays = {backoff.delay_seconds(3, base=BASE, maximum=MAXIMUM) for _ in range(100)}

    assert len(delays) > 90


def test_first_attempt_is_not_treated_as_a_negative_exponent() -> None:
    assert _delay(1) >= BASE / 2
    assert _delay(0) >= BASE / 2
