# How WarmBatch estimates reuse

## One cache

A request is an ordered sequence of nonnegative token IDs. Split it into blocks of width `B`. Intern every complete block as the exact pair `(parent node, block contents)`, starting from a root per cache domain. Equality is checked on the complete key. A repeated suffix after a different first block cannot match. A final partial block consumes a slot but cannot be reused.

The simulated engine starts empty. At admission it reuses the longest resident prefix up to `floor((length - 1) / B)` blocks, retaining an input token to compute logits. After each request the engine returns blocks in reverse order, placing the root nearest the top of the recency stack. A partial block is distinct on every use. This is a serial model with one canonical copy of each complete prefix block. There is no decode allocation, concurrent pinning, hash-only collision, cross-device routing or partial-hit attention.

The details are motivated by [vLLM's cache design](https://docs.vllm.ai/en/stable/design/prefix_caching/) and [the v0.28.0 token cap](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/kv_cache_manager.py). The engine can allocate duplicate or private blocks and serve multiple requests at once. The model gives an estimate under the assumptions above.

## All capacities in one trace

Consider one infinite recency stack. An item at rank `r` (starting at one) is present in a finite LRU cache of `K` slots exactly when `r <= K`. Every ancestor was used at least as recently as its descendants. A hit on a deep block therefore implies hits on every ancestor.

Group live stack entries by their last request. Each older request retains only a suffix of its original blocks, because subsequent requests always touch a prefix. On a revisit, the first rank of a run last touched at step `t` equals one plus the count of live entries touched after `t`. Later blocks from that step occupy consecutive ranks. The planner computes all ranks **before** promoting anything.

A Fenwick tree holds the number of live entries per last-touch step. Reused blocks move from the older counts to the current step. Each stored run `(r, m)` contributes `min(m, max(0, K - r + 1))` cache hits. Multiply by `B` to get token hits. This gives a monotone curve for a fixed order and supports binary search for the minimum capacity reaching a target. The lowest allowed budget fits the longest input rounded up to a full block.

For `N` rows, `M` block occurrences and `R` runs of matching previous touches, tracing costs `O(M + (N + R) log N)` after interning. Interning reads every input token and temporarily stores the distinct block contents. The implementation is in-memory. Sorting also compares shared paths, so exceptionally long common prefixes can increase sorting time.

## Classifying misses

`trace.explain(capacity)` returns one record per execution slot. For a row of length `L`, there are `E = floor((L - 1) / B) * B` eligible tokens. Sum all run lengths and multiply by the block width to obtain `S`, the hits in this order at infinite capacity. Let `H` be the hits at the selected budget.

| Field | Count | Meaning |
| --- | ---: | --- |
| `cached` | `H` | Immediately reusable |
| `evicted` | `S - H` | Seen earlier, now beyond the modeled capacity |
| `unseen` | `E - S` | First use or no prior matching prefix in this domain |
| `tail` | `L - E` | Final partial or aligned block needed for logits |

These disjoint counts sum to `L`. Their interpretation is conditional on the order, cache domains and model. An unseen block can be a genuinely new document, a template divergence or a different adapter. The trace cannot infer user intent or an engine's actual reason for a miss.

## Which order?

Keep the repeated part of each path, dropping the suffix starting at the first unique block. Stable-sort these paths by first-seen node IDs inside each disjoint window. This keeps children under a common parent adjacent and retains input order among equal shared paths. Cache state carries across windows.

Compare this candidate against the input order at the requested budget. Apply the candidate only if it has strictly more predicted token hits. This heuristic searches two orders. It makes no claim of a global optimum. HTML replay compares the two candidates again as the budget changes, even when the original choice was to leave the batch alone.

## Independent replicas

Each worker starts cold with equal capacity. A reuse in a contiguous shard is valid if and only if its last touch is in the same shard and its stack rank fits. Every newer touch is inside the shard as well, so that rank is unchanged. A crossing reuse incurs a cold computation. Per-shard load is uncached input tokens plus a configurable nonnegative overhead per row.

For a fixed order, extending either end of a contiguous shard cannot reduce its modeled load. When discarding a prefix, any lost hits in the remaining suffix can be charged to first computations in the discarded prefix, at most once per distinct block. Given a maximum allowed load, taking the longest feasible shard leaves a suffix no more expensive to cover than any shorter first cut would. Binary search therefore finds the minimum maximum load over contiguous cuts. Reserving at least one row per remaining worker produces exactly the requested shard count.

WarmBatch compares these cuts for input and prefix order. Ties favor lower total work among the two returned cuts, then input order. The guarantee is restricted to maximum modeled load for those two orders under this serial model. No exact execution-time, decode or arbitrary-routing optimality is implied.

## Validation

- [Bounded LRU oracle](tests/test_core.py) compares full prefix slices with the rank model at multiple capacities, including exact block boundaries and partial suffixes.
- [Exhaustive shard oracle](tests/test_shards.py) enumerates cuts of both orders in small batches, cold-starting the bounded LRU model for each segment.
- [Browser differential tests](tests/test_browser_model.py) compare the independent JavaScript and Python implementations on 300 deterministic workloads.
- [Measured GPU runs](benchmarks/README.md) report the gap between simulated reuse and engine counters.
