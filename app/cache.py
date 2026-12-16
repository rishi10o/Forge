"""A bounded LRU cache with an observable hit rate.

Bounded because an unbounded cache is a memory leak with a plausible excuse: it
grows with every distinct input the process has ever seen, and the failure mode is
an OOM kill mid-job rather than anything that looks like a cache problem. Evicting
the least recently used entry keeps the footprint flat.

The counters exist so the benchmark can report the cache's effect instead of
asserting it. At a low hit rate a cache is pure overhead, and counting is the only
way to tell.

functools.lru_cache would be fine for a pure function with small arguments, but it
keys on the arguments, so the cache would hold a second copy of every input text,
and its size is fixed at decoration time rather than read from config.
"""

import threading
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    misses: int
    entries: int
    capacity: int

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


class ResultCache[V]:
    """Process-local, LRU-evicting, thread-safe.

    Process-local rather than shared through Redis: the values here are cheap to
    recompute and expensive to serialise, so a network round trip to fetch one can
    cost more than the computation it avoids. A shared cache earns its keep when the
    work is expensive and the result is small, which is not this case.

    A capacity of 0 disables it, which keeps "measure it with the cache off" a
    config change rather than a code change.
    """

    def __init__(self, *, capacity: int) -> None:
        self._capacity = max(capacity, 0)
        self._entries: OrderedDict[str, V] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> V | None:
        with self._lock:
            if key not in self._entries:
                self._misses += 1
                return None
            # Touching on read is what makes this LRU rather than first-in-first-out:
            # a hot key must not be evicted just because it was inserted long ago.
            self._entries.move_to_end(key)
            self._hits += 1
            return self._entries[key]

    def put(self, key: str, value: V) -> None:
        if self._capacity == 0:
            return
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                entries=len(self._entries),
                capacity=self._capacity,
            )

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
