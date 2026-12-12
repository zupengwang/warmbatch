"""Contiguous, minimax splitting for independent, cold inference replicas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from .core import Plan, Trace, _positive

T = TypeVar("T")


@dataclass(frozen=True)
class Distribution:
    """One nonempty tuple of original input indices per replica."""

    indices: tuple[tuple[int, ...], ...]
    prefill: tuple[int, ...]
    overhead: int

    @property
    def loads(self) -> tuple[int, ...]:
        """Modeled prefill plus the caller's per-request penalty, in token equivalents."""
        return tuple(
            cost + self.overhead * len(part)
            for part, cost in zip(self.indices, self.prefill, strict=True)
        )

    @property
    def order(self) -> tuple[int, ...]:
        return tuple(i for part in self.indices for i in part)

    def apply(self, rows: Sequence[T]) -> list[list[T]]:
        """Partition aligned rows, retaining original objects."""
        if len(rows) != sum(map(len, self.indices)):
            raise ValueError("wrong request count")
        return [[rows[i] for i in part] for part in self.indices]

    def restore(self, outputs: Sequence[Sequence[T]]) -> list[T]:
        """Join replica outputs. Both replica order and within-replica order matter."""
        if len(outputs) != len(self.indices) or any(
            len(part) != len(result) for part, result in zip(self.indices, outputs, strict=True)
        ):
            raise ValueError("expected one ordered result per row in each shard")
        restored = [item for result in outputs for item in result]
        for part, result in zip(self.indices, outputs, strict=True):
            for idx, item in zip(part, result, strict=True):
                restored[idx] = item
        return restored


def _split(trace: Trace, budget: int, workers: int, overhead: int) -> Distribution:
    """Find a cut minimizing the heaviest worker for this *fixed* order.

    If a reuse's previous slot lies inside the segment, every intervening
    touch also lies inside it. Its stack rank carries over unchanged. Other
    reuses are cold. A suffix costs at most the parent segment: each lost
    boundary hit is charged to a first computation in the discarded prefix.
    Thus longest feasible segments minimize segment count at a fixed limit.
    """
    b = trace.block_size
    count = len(trace.order)
    discounts = [
        [
            (old, b * min(size, budget // b - rank + 1))
            for old, (rank, size) in zip(prev, row, strict=True)
            if rank <= budget // b
        ]
        for row, prev in zip(trace.runs, trace.previous, strict=True)
    ]

    def greedy(limit: int, exact: bool = False) -> list[tuple[int, int, int]]:
        parts: list[tuple[int, int, int]] = []
        start = load = 0
        for slot, length in enumerate(trace.lengths):
            added = length + overhead
            for previous, amount in discounts[slot]:
                if previous < start:
                    break  # parent touches are always at least as recent as children
                added -= amount
            reserve = exact and count - slot == workers - len(parts) - 1
            if slot > start and (load + added > limit or reserve):
                parts.append((start, slot, load))
                start = slot
                load = length + overhead  # first request in this worker is cold
            else:
                load += added
        parts.append((start, count, load))
        return parts

    lo, hi = max(trace.lengths) + overhead, trace.total + overhead * count
    while lo < hi:
        mid = (lo + hi) // 2
        if len(greedy(mid)) <= workers:
            hi = mid
        else:
            lo = mid + 1
    cuts = greedy(lo, exact=True)
    return Distribution(
        indices=tuple(trace.order[s:e] for s, e, _ in cuts),
        prefill=tuple(load - overhead * (e - s) for s, e, load in cuts),
        overhead=overhead,
    )


def distribute(p: Plan, workers: int, *, overhead: int = 0) -> Distribution:
    """Minimize the largest modeled load among contiguous cuts of two orders.

    Workers have identical, independent caches. Each starts empty. The two
    orders are caller order and windowed prefix order, even when a single
    engine can hold the full working set. No workers or network calls are
    started. Optionally price decode as a fixed number of tokens per request.
    """
    _positive("workers", workers)
    if workers > len(p.order):
        raise ValueError("workers cannot exceed request count")
    if type(overhead) is not int or overhead < 0:
        raise ValueError("overhead must be a nonnegative integer")
    candidates = [p.before] if p.candidate is p.before else [p.before, p.candidate]
    return min(
        (_split(trace, p.cache_tokens, workers, overhead) for trace in candidates),
        key=lambda d: (max(d.loads), sum(d.loads)),
    )
