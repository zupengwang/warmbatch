"""Compare even row counts and cold-cache balancing. CPU only, synthetic tokens."""

from warmbatch import distribute, plan


def demo():
    # Sixteen questions about document 1, and two each about documents 2..9.
    rows = [
        [doc] * 1024 + [100 + question]
        for doc in range(1, 10)
        for question in range(16 if doc == 1 else 2)
    ]
    budget = 4096
    even = [rows[i : i + 8] for i in range(0, len(rows), 8)]
    input_loads = []
    for shard in even:
        trace = plan(shard, cache_tokens=budget).before
        input_loads.append(trace.total - trace.cached(budget))
    print("By row count:", input_loads)
    layout = distribute(plan(rows, cache_tokens=budget), workers=4)
    print("By uncached tokens:", list(layout.prefill))
    print("Rows per worker:", list(map(len, layout.indices)))
    # Stand in for four independent generate() calls. Preserve order within each.
    outputs = [[job[-1] for job in jobs] for jobs in layout.apply(rows)]
    assert layout.restore(outputs) == [row[-1] for row in rows]


if __name__ == "__main__":
    demo()
