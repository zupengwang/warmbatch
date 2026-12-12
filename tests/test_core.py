import random
import unittest
from collections import OrderedDict

from warmbatch import Reuse, plan


def simulate(rows, keys, order, block, slots):
    """Slow independent bounded reference: compare full token slices directly."""
    lru = OrderedDict()
    hits = []
    for i in order:
        row = rows[i]
        path = [(keys[i], tuple(row[:end])) for end in range(block, len(row) + 1, block)]
        matched = 0
        for node in path[: (len(row) - 1) // block]:
            if node not in lru:
                break
            matched += block
        hits.append(matched)
        if len(row) % block:
            lru[object()] = True
        for node in reversed(path):
            lru[node] = True
            lru.move_to_end(node)
        while len(lru) > slots:
            lru.popitem(last=False)
    return tuple(hits)


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.rows = [[1, 2, 3], [3, 4, 5], [1, 2, 6], [3, 4, 7]]

    def test_round_trip_and_exact_budget(self):
        p = plan(self.rows, cache_tokens=4, block_size=2)
        self.assertEqual(p.order, (0, 2, 1, 3))
        self.assertEqual(p.saved_tokens, 4)
        self.assertEqual(p.before.hits(4), (0, 0, 0, 0))
        self.assertEqual(p.after.hits(4), (0, 2, 0, 2))
        self.assertEqual(p.before.capacity_for(4), 6)
        self.assertEqual(p.before.capacity_for(5), None)
        self.assertEqual(p.before.minimum, 4)
        self.assertEqual(p.before.saturation, 6)
        self.assertEqual(p.after.saturation, 4)
        self.assertEqual(p.cache_tokens, 4)
        payloads = [object(), 1, None, {"id": "row"}]
        for a, b in zip(payloads, p.restore(p.apply(payloads)), strict=True):
            self.assertIs(a, b)
        self.assertEqual(p.order, plan(iter(self.rows), block_size=2).order)

    def test_aligned_terminal_block(self):
        p = plan([[1, 2], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4]], block_size=2)
        self.assertEqual(p.before.hits(4), (0, 0, 2, 2, 2))

    def test_miss_attribution(self):
        p = plan(self.rows, cache_tokens=4, block_size=2)
        self.assertEqual(p.before.explain(4)[0], Reuse(0, 0, 2, 1))
        self.assertEqual(p.before.explain(4)[2], Reuse(0, 2, 0, 1))
        self.assertEqual(p.before.explain(6)[2], Reuse(2, 0, 0, 1))
        self.assertEqual(p.after.explain(4)[1], Reuse(2, 0, 0, 1))
        aligned = plan([[1, 2, 3, 4]] * 2, block_size=2)
        self.assertEqual(aligned.after.explain(4)[1], Reuse(2, 0, 0, 2))
        domains = plan([[1, 2, 3]] * 2, keys=["a", "b"], block_size=2)
        self.assertEqual(domains.before.explain(20)[1], Reuse(0, 0, 2, 1))

    def test_same_tail_never_matches_different_parent(self):
        p = plan([b"abcd!", b"zzcd!"], block_size=2)
        self.assertEqual(p.before.cached(1000), 0)

    def test_keys_and_window(self):
        no_share = plan(self.rows, keys=range(4), block_size=2)
        self.assertEqual(no_share.before.cached(100), 0)
        self.assertEqual(no_share.order, tuple(range(4)))
        windowed = plan(self.rows, window=2, block_size=2)
        self.assertEqual(windowed.order, tuple(range(4)))
        self.assertEqual(windowed.before.cached(6), 4)
        self.assertEqual(plan(self.rows, cache_tokens=6, block_size=2).order, tuple(range(4)))
        self.assertEqual(plan([b"x"], block_size=16).cache_tokens, 16)

    def test_domain_hash_collision_does_not_merge(self):
        class Key:
            def __hash__(self):
                return 1

        p = plan([b"abcd!"] * 2, keys=[Key(), Key()], block_size=2)
        self.assertEqual(p.before.cached(100), 0)

    def test_guards(self):
        for rows in [[], [[]], ["a"], [[1, False]], [[-1]], [[1.2]], [None]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                plan(rows)
        for options in [
            {"block_size": 0},
            {"window": -1},
            {"cache_tokens": 0},
            {"cache_tokens": 1},
            {"block_size": True},
            {"keys": []},
            {"keys": [[], 2, 3, 4]},
        ]:
            with self.subTest(opts=options), self.assertRaises(ValueError):
                plan(self.rows, **options)
        p = plan(self.rows)
        for func in (p.apply, p.restore):
            with self.assertRaises(ValueError):
                func([None] * 3)
        with self.assertRaises(ValueError):
            p.before.capacity_for(-1)
        with self.assertRaises(ValueError):
            p.before.hits(2)

    def test_randomized_stack_distance_vs_bounded_lru(self):
        rng = random.Random(9917)
        for case in range(250):
            b = rng.randint(1, 5)
            rows = []
            for _ in range(rng.randint(2, 28)):
                base = rng.choice(rows) if rows else []
                prefix = base[: rng.randint(0, len(base) + 4)]
                rows.append(prefix + rng.choices(range(4), k=rng.randint(int(not prefix), 9)))
            keys = rng.choices([0, 0, 0, 1], k=len(rows))
            size = (max(map(len, rows)) + b - 1) // b
            budget = (size + rng.randint(0, 4)) * b
            window = rng.randint(1, len(rows))
            p = plan(rows, keys=keys, window=window, cache_tokens=budget, block_size=b)
            self.assertGreaterEqual(p.saved_tokens, 0)
            self.assertEqual(sorted(p.order), list(range(len(rows))))
            self.assertEqual(p.restore(p.apply(rows)), rows)
            self.assertTrue(all(j // window == i // window for j, i in enumerate(p.order)))
            for trace in (p.before, p.after):
                expected_max = simulate(rows, keys, trace.order, b, 1_000_000)
                self.assertEqual(trace.hits(trace.saturation), expected_max)
                for row, limit, length in zip(
                    trace.explain(budget), expected_max, trace.lengths, strict=True
                ):
                    self.assertEqual(row.cached + row.evicted, limit)
                    self.assertEqual(limit + row.unseen + row.tail, length)
                    self.assertTrue(0 < row.tail <= b)
                    self.assertGreaterEqual(min(row.cached, row.evicted, row.unseen), 0)
                if trace.saturation > trace.minimum:
                    self.assertLess(trace.cached(trace.saturation - b), sum(expected_max))
                for slots in {size, size + 1, size + 5, 2 * size, budget // b, 1000}:
                    expect = simulate(rows, keys, trace.order, b, slots)
                    self.assertEqual(trace.hits(slots * b), expect, (case, slots, b))
                    cap = trace.capacity_for(sum(expect))
                    self.assertLessEqual(cap, slots * b)
                    if cap > trace.minimum:
                        self.assertLess(trace.cached(cap - b), sum(expect))


if __name__ == "__main__":
    unittest.main()
