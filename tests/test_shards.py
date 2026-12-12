import itertools
import random
import unittest

from test_core import simulate

from warmbatch import distribute, plan


class TestShards(unittest.TestCase):
    def test_group_when_single_worker_is_already_warm(self):
        rows = [[x] * 16 + [i] for i in range(4) for x in range(4)]
        p = plan(rows, cache_tokens=512, block_size=4)
        self.assertEqual(p.order, tuple(range(16)))
        split = distribute(p, 4)
        self.assertEqual(split.prefill, (20, 20, 20, 20))
        self.assertEqual(split.restore(split.apply(rows)), rows)
        self.assertEqual(len(set(split.order)), len(rows))
        self.assertEqual(distribute(p, 1).order, p.order)

    def test_skew(self):
        rows = [[0] * 200 + [i] for i in range(12)] + [[j] * 200 for j in range(1, 5)]
        d = distribute(plan(rows, block_size=4, cache_tokens=204), 2)
        self.assertLess(max(d.loads), 820)
        self.assertNotEqual(len(d.indices[0]), len(d.indices[1]))

    def test_exhaustive_cuts(self):
        rng = random.Random(45)
        for _ in range(180):
            n, b = rng.randint(2, 9), rng.randint(1, 4)
            workers, overhead = rng.randint(1, n), rng.randint(0, 7)
            rows = []
            for _ in range(n):
                prefix = rng.choice(rows)[: rng.randint(1, 9)] if rows else []
                rows.append(prefix + rng.choices(range(3), k=rng.randint(int(not prefix), 6)))
            keys = rng.choices([1, 1, 2], k=n)
            cap = ((max(map(len, rows)) + b - 1) // b + rng.randint(0, 2)) * b
            p = plan(rows, keys=keys, cache_tokens=cap, block_size=b, window=rng.randint(1, n))
            d = distribute(p, workers, overhead=overhead)
            self.assertEqual(len(d.indices), workers)
            self.assertEqual(d.restore(d.apply(rows)), rows)

            def load(segment, rows=rows, keys=keys, b=b, cap=cap, overhead=overhead):
                hits = simulate(rows, keys, segment, b, cap // b)
                return sum(len(rows[j]) + overhead for j in segment) - sum(hits)

            self.assertEqual(d.loads, tuple(load(s) for s in d.indices))
            best = sum(map(len, rows)) + n * overhead
            for trace in (p.before, p.candidate):
                for cuts in itertools.combinations(range(1, n), workers - 1):
                    indices = (0, *cuts, n)
                    cost = max(load(trace.order[i:j]) for i, j in itertools.pairwise(indices))
                    best = min(best, cost)
            self.assertEqual(max(d.loads), best, (d, p, rows))

    def test_guards(self):
        p = plan([[1], [2]])
        for n in (False, 0, -1, 3):
            with self.assertRaises(ValueError):
                distribute(p, n)
        with self.assertRaises(ValueError):
            distribute(p, 2, overhead=-1)
        d = distribute(p, 2)
        for items in ([], [[], [1, 2]], [[1]]):
            with self.assertRaises(ValueError):
                d.restore(items)
        with self.assertRaises(ValueError):
            d.apply([])


if __name__ == "__main__":
    unittest.main()
