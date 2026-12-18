"""What to submit.

Two knobs matter for interpreting results. `duplicate_ratio` controls how often the
same text repeats, which sets the ceiling on the result cache's hit rate: a workload
of all-unique texts measures the model, one of a single repeated text measures the
cache, and the difference between the two runs is the cache's effect.
`idempotent` decides whether submissions carry a key, which is what the duplicate
suppression path is measured with.
"""

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

_CORPUS = (
    "the claim query is one statement so exactly one worker wins",
    "a queue is a place where latency accumulates",
    "retries without jitter synchronise into a thundering herd",
    "postgres is the source of truth and redis is a signal",
    "a visibility timeout returns work a dead worker was holding",
    "batching trades latency for throughput on a cpu model",
    "idempotency is what makes at-least-once delivery survivable",
    "backpressure is a fast refusal instead of an unbounded wait",
)


_SUFFIX_CHARS = 32


@dataclass(frozen=True, slots=True)
class Workload:
    job_type: str
    duplicate_ratio: float = 0.0
    idempotent: bool = False
    sleep_seconds: float = 0.05

    def payloads(self, *, count: int, rng: random.Random | None = None) -> Iterator[dict[str, Any]]:
        generator = rng or random.Random()
        repeatable = _repeatable_texts()
        for index in range(count):
            yield self._payload(index, generator, repeatable)

    def _payload(self, index: int, rng: random.Random, repeatable: Sequence[str]) -> dict[str, Any]:
        if self.job_type == "sleep":
            return {"seconds": self.sleep_seconds}
        if self.job_type == "echo":
            return {"index": index}

        slot = index % len(_CORPUS)
        if rng.random() < self.duplicate_ratio:
            return {"text": repeatable[slot]}
        return {"text": _with_suffix(_CORPUS[slot], uuid4().hex)}

    def key_for(self, index: int) -> str | None:
        return f"load-{index}" if self.idempotent else None


def _with_suffix(base: str, suffix: str) -> str:
    return f"{base} {suffix[:_SUFFIX_CHARS]}"


def _repeatable_texts() -> Sequence[str]:
    """The texts duplicates are drawn from, built exactly like the unique ones.

    Repeating a bare corpus sentence would make duplicate payloads shorter than
    unique ones by the length of the suffix, and the embedding model's work scales
    with input length. A cached run would then look faster partly because it was
    embedding less text, and the cache's measured effect would be overstated by an
    amount nobody could separate out afterwards.
    """
    fixed = random.Random(0)
    return [_with_suffix(base, f"{fixed.getrandbits(128):032x}") for base in _CORPUS]
