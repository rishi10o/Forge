"""Summarising a set of latency samples.

Percentiles are nearest-rank on the sorted samples, not interpolated. An
interpolated p99 reports a number that no request actually experienced, which is
fine for a smooth distribution and misleading for a latency distribution: those are
heavy-tailed, and the tail is the part being reported.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

QUANTILES = (0.50, 0.90, 0.99, 0.999)


def percentile(sorted_samples: Sequence[float], quantile: float) -> float:
    if not sorted_samples:
        return float("nan")

    rank = max(0, min(len(sorted_samples) - 1, round(quantile * len(sorted_samples) + 0.5) - 1))
    return sorted_samples[rank]


@dataclass(frozen=True, slots=True)
class Distribution:
    count: int
    mean: float
    min: float
    max: float
    quantiles: dict[float, float] = field(default_factory=dict)

    @classmethod
    def of(cls, samples: Sequence[float]) -> "Distribution":
        if not samples:
            return cls(count=0, mean=float("nan"), min=float("nan"), max=float("nan"))

        ordered = sorted(samples)
        return cls(
            count=len(ordered),
            mean=sum(ordered) / len(ordered),
            min=ordered[0],
            max=ordered[-1],
            quantiles={q: percentile(ordered, q) for q in QUANTILES},
        )

    def __str__(self) -> str:
        if not self.count:
            return "no samples"
        cells = " ".join(f"p{q * 100:g}={self.quantiles[q] * 1000:.0f}ms" for q in QUANTILES)
        return f"n={self.count} mean={self.mean * 1000:.0f}ms {cells} max={self.max * 1000:.0f}ms"
