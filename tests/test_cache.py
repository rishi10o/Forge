from app.cache import ResultCache

CAPACITY = 3


def _cache(capacity: int = CAPACITY) -> ResultCache[str]:
    return ResultCache[str](capacity=capacity)


def test_a_stored_value_comes_back() -> None:
    cache = _cache()
    cache.put("a", "one")

    assert cache.get("a") == "one"


def test_an_unknown_key_returns_none() -> None:
    assert _cache().get("missing") is None


def test_the_cache_never_grows_past_its_capacity() -> None:
    cache = _cache()

    for index in range(100):
        cache.put(str(index), "value")

    # An unbounded cache grows with every distinct input the process has ever seen,
    # and fails as an OOM kill mid-job rather than as anything cache-shaped.
    assert cache.stats().entries == CAPACITY


def test_the_least_recently_used_entry_is_evicted() -> None:
    cache = _cache()
    cache.put("a", "one")
    cache.put("b", "two")
    cache.put("c", "three")

    cache.put("d", "four")

    assert cache.get("a") is None
    assert cache.get("d") == "four"


def test_reading_an_entry_protects_it_from_eviction() -> None:
    cache = _cache()
    cache.put("a", "one")
    cache.put("b", "two")
    cache.put("c", "three")

    cache.get("a")
    cache.put("d", "four")

    # This is the difference between LRU and FIFO: a hot key must not be evicted
    # just because it was inserted a long time ago.
    assert cache.get("a") == "one"
    assert cache.get("b") is None


def test_overwriting_a_key_does_not_consume_a_second_slot() -> None:
    cache = _cache()

    cache.put("a", "one")
    cache.put("a", "two")

    assert cache.stats().entries == 1
    assert cache.get("a") == "two"


def test_hits_and_misses_are_counted() -> None:
    cache = _cache()
    cache.put("a", "one")

    cache.get("a")
    cache.get("a")
    cache.get("b")

    stats = cache.stats()
    assert (stats.hits, stats.misses) == (2, 1)
    assert stats.hit_rate == 2 / 3


def test_the_hit_rate_of_an_unused_cache_is_zero_not_an_error() -> None:
    # Reported as a gauge, so it has to have a value before the first request.
    assert _cache().stats().hit_rate == 0.0


def test_a_capacity_of_zero_disables_caching() -> None:
    cache = _cache(capacity=0)

    cache.put("a", "one")

    # Turning the cache off for a benchmark run should be a config change, not a
    # code change.
    assert cache.get("a") is None
    assert cache.stats().entries == 0


def test_a_negative_capacity_is_treated_as_disabled() -> None:
    cache = _cache(capacity=-5)

    cache.put("a", "one")

    assert cache.stats().capacity == 0
    assert cache.get("a") is None


def test_clearing_resets_the_entries_and_the_counters() -> None:
    cache = _cache()
    cache.put("a", "one")
    cache.get("a")

    cache.clear()

    stats = cache.stats()
    assert (stats.entries, stats.hits, stats.misses) == (0, 0, 0)
