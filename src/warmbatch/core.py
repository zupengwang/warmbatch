"""Offline prefix locality with an all-capacities LRU stack-distance model."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")
# (first 1-based stack rank, count of consecutive blocks)
Run = tuple[int, int]


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class Reuse:
    """One request's disjoint token counts in the serial model."""

    cached: int  # previously seen and still resident
    evicted: int  # would have hit with unlimited capacity in this order
    unseen: int  # no earlier matching eligible prefix block in this domain
    tail: int  # incomplete final block or full block containing the final token


@dataclass(frozen=True)
class Trace:
    """A serial, cold-start estimate. All per-row fields are in execution order."""

    order: tuple[int, ...]
    lengths: tuple[int, ...]
    runs: tuple[tuple[Run, ...], ...]
    block_size: int
    previous: tuple[tuple[int, ...], ...]  # previous slot per rank run, zero-based

    @property
    def total(self) -> int:
        return sum(self.lengths)

    @property
    def minimum(self) -> int:
        """Slots needed to fit the longest input, rounded up to a block."""
        b = self.block_size
        return ((max(self.lengths) + b - 1) // b) * b

    @property
    def saturation(self) -> int:
        """Smallest modeled cache reaching all possible hits in this order."""
        last = max((rank + size - 1 for row in self.runs for rank, size in row), default=0)
        return max(self.minimum, last * self.block_size)

    def hits(self, capacity: int) -> tuple[int, ...]:
        """Return reusable input tokens for each execution slot at this capacity."""
        _positive("capacity", capacity)
        if capacity < self.minimum:
            raise ValueError(f"capacity must fit one input (at least {self.minimum} slots)")
        b = self.block_size
        limit = capacity // b
        return tuple(
            b * sum(min(size, max(0, limit - rank + 1)) for rank, size in row) for row in self.runs
        )

    def cached(self, capacity: int) -> int:
        """Total reusable input tokens, never a timing prediction."""
        return sum(self.hits(capacity))

    def explain(self, capacity: int) -> tuple[Reuse, ...]:
        """Attribute all input tokens in execution order, without engine telemetry."""
        b = self.block_size
        result = []
        for length, row, hits in zip(self.lengths, self.runs, self.hits(capacity), strict=True):
            eligible = (length - 1) // b * b
            seen = b * sum(count for _, count in row)
            result.append(Reuse(hits, seen - hits, eligible - seen, length - eligible))
        return tuple(result)

    def capacity_for(self, target: int) -> int | None:
        """Smallest whole-block capacity reaching target total hits, or None."""
        if type(target) is not int or target < 0:
            raise ValueError("target must be a nonnegative integer")
        b = self.block_size
        lo, hi = self.minimum // b, self.saturation // b
        if self.cached(hi * b) < target:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if self.cached(mid * b) >= target:
                hi = mid
            else:
                lo = mid + 1
        return lo * b


@dataclass(frozen=True)
class Plan:
    """A permutation plus two comparable traces. No prompt contents are stored."""

    before: Trace
    after: Trace
    cache_tokens: int
    window: int
    candidate: Trace

    @property
    def order(self) -> tuple[int, ...]:
        """Original row index for each new execution slot."""
        return self.after.order

    @property
    def saved_tokens(self) -> int:
        """Predicted reduction in tokens requiring prefill at the chosen budget."""
        return self.after.cached(self.cache_tokens) - self.before.cached(self.cache_tokens)

    def apply(self, rows: Sequence[T]) -> list[T]:
        """Permute any aligned sequence, e.g. original requests or per-row options."""
        if len(rows) != len(self.order):
            raise ValueError(f"expected {len(self.order)} rows, got {len(rows)}")
        return [rows[i] for i in self.order]

    def restore(self, outputs: Sequence[T]) -> list[T]:
        """Restore one result per execution slot to caller order."""
        if len(outputs) != len(self.order):
            raise ValueError(f"expected {len(self.order)} outputs, got {len(outputs)}")
        restored = list(outputs)
        for slot, original in enumerate(self.order):
            restored[original] = outputs[slot]
        return restored


class _Recency:
    """Fenwick tree of live block counts by last-touch request (1-based)."""

    def __init__(self, n: int):
        self.tree = [0] * (n + 1)
        self.total = 0

    def add(self, t: int, delta: int) -> None:
        self.total += delta
        while t < len(self.tree):
            self.tree[t] += delta
            t += t & -t

    def newer(self, t: int) -> int:
        count = self.total
        while t:
            count -= self.tree[t]
            t -= t & -t
        return count


@dataclass(frozen=True, slots=True)
class _Path:
    length: int
    blocks: tuple[int, ...]


def _index(
    rows: Sequence[Sequence[int]], block: int, keys: Sequence[Hashable] | None
) -> tuple[list[_Path], list[int]]:
    # Intern (parent, full block) edges. Keys are compared by equality, so a
    # Python hash collision cannot merge unrelated paths. Negative IDs are roots.
    roots: dict[Hashable, int] = {}
    edges: dict[tuple[int, tuple[int, ...]], int] = {}
    counts = [0]
    paths = []
    for i, row in enumerate(rows):
        if not isinstance(row, Sequence) or isinstance(row, str) or not row:
            raise ValueError(f"row {i}: expected a nonempty sequence of token IDs")
        if not isinstance(row, bytes) and any(type(v) is not int or v < 0 for v in row):
            raise ValueError(f"row {i}: expected nonnegative integer token IDs")
        key = keys[i] if keys is not None else None
        try:
            parent = roots.setdefault(key, -1 - len(roots))
        except TypeError as exc:
            raise ValueError(f"row {i}: cache key must be hashable") from exc
        chain = []
        for j in range(0, len(row) - block + 1, block):
            parent = edges.setdefault((parent, tuple(row[j : j + block])), len(counts))
            if parent == len(counts):
                counts.append(0)
            counts[parent] += 1
            chain.append(parent)
        paths.append(_Path(len(row), tuple(chain)))
    return paths, counts


def _trace(paths: list[_Path], order: tuple[int, ...], block: int, n_nodes: int) -> Trace:
    """Record block ranks before each request, in runs of common last touch.

    Release leaf-to-root, making each ancestor more recent than any descendant.
    At time t, the surviving part of every earlier request is a suffix. A revisit
    can only take a prefix of that suffix. Its first rank is exactly one plus
    the number of blocks whose most recent request is newer. Query every run
    before moving any of them so this is a *pre-request* cache snapshot.
    """
    stack = _Recency(len(paths))
    last = [0] * n_nodes
    records: list[tuple[Run, ...]] = []
    history: list[tuple[int, ...]] = []
    for t, index in enumerate(order, 1):
        p = paths[index]
        ids = p.blocks
        eligible = (p.length - 1) // block  # retain one token to compute logits
        runs: list[Run] = []
        moves: list[tuple[int, int]] = []
        i = 0
        while i < len(ids) and (previous := last[ids[i]]):
            j = i + 1
            while j < len(ids) and last[ids[j]] == previous:
                j += 1
            if i < eligible:
                runs.append((stack.newer(previous) + 1, min(eligible, j) - i))
            moves.append((previous, j - i))
            i = j
        for previous, size in moves:
            stack.add(previous, -size)
        # An incomplete block consumes a slot but cannot match a later prefix.
        stack.add(t, (p.length + block - 1) // block)
        for node in ids:
            last[node] = t
        records.append(tuple(runs))
        history.append(tuple(old - 1 for old, _ in moves[: len(runs)]))
    return Trace(
        order, tuple(paths[i].length for i in order), tuple(records), block, tuple(history)
    )


def plan(
    token_ids: Iterable[Sequence[int]],
    *,
    cache_tokens: int | None = None,
    block_size: int = 16,
    window: int | None = None,
    keys: Iterable[Hashable] | None = None,
) -> Plan:
    """Plan independent requests. Supply already-rendered token IDs for best fidelity.

    A cache key identifies a sharing domain, e.g. (model, adapter, tenant). It
    affects modeling only. Enforce isolation separately in the serving engine.
    Windows are disjoint input chunks. Cache state carries across boundaries.
    With no budget, optimize at the smallest cache fitting the longest input.
    A tie or regression at the selected budget preserves the original order.
    """
    _positive("block_size", block_size)
    rows = list(token_ids)
    if not rows:
        raise ValueError("expected at least one request")
    domains = None if keys is None else list(keys)
    if domains is not None and len(domains) != len(rows):
        raise ValueError("keys must have one entry per request")
    n = len(rows)
    if window is None:
        window = n
    _positive("window", window)
    paths, counts = _index(rows, block_size, domains)
    before = _trace(paths, tuple(range(n)), block_size, len(counts))
    if cache_tokens is None:
        cache_tokens = before.minimum
    _positive("cache_tokens", cache_tokens)
    original_hits = before.cached(cache_tokens)
    if window == 1 or max(counts) < 2:
        return Plan(before, before, cache_tokens, window, before)

    def shared(i: int) -> tuple[int, ...]:
        ids = paths[i].blocks
        # A unique block can never have a shared descendant. Look only at
        # repeated edges. Stable sort keeps unrelated siblings in input order.
        end = next((j for j, node in enumerate(ids) if counts[node] == 1), len(ids))
        return ids[:end]

    order = tuple(
        i
        for start in range(0, n, window)
        for i in sorted(range(start, min(start + window, n)), key=shared)
    )
    if order == before.order:
        return Plan(before, before, cache_tokens, window, before)
    candidate = _trace(paths, order, block_size, len(counts))
    after = candidate if candidate.cached(cache_tokens) > original_hits else before
    return Plan(before, after, cache_tokens, window, candidate)
