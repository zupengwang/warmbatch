# WarmBatch

**Find out whether reordering an offline LLM batch is worth it before you rent a GPU.**

[Try the interactive replay](https://zupix.me/warmbatch/) · [中文](README.zh-CN.md) · [Download](https://github.com/zupengwang/warmbatch/releases/latest) · [Benchmarks](benchmarks/README.md) · [Agent skill](skills/warmbatch/SKILL.md)

[![Measured on an RTX 3090. Six cold-cache runs per order, 144 shuffled SQuAD requests. Shuffled 11.97 seconds, WarmBatch 5.57 seconds, token sort 5.49 seconds.](docs/preview.svg)](https://zupix.me/warmbatch/)

Imagine answering six questions about each of 24 documents. Shuffle the questions and the model may read a document six times. Run related questions together and it can reuse most of that work. WarmBatch estimates the difference at your cache budget, groups independent requests when it helps, and restores the caller's order.

**Already sorting your prompts?** Keep that as a baseline. A simple token sort was slightly faster in our main run. WarmBatch adds miss attribution, a cache-sizing curve, bounded reordering, cache-domain keys, reversible JSONL, and balanced splits across independent replicas. The core runs on Python 3.10+ with zero runtime dependencies.

## Try it in a minute

[Open the demo](https://zupix.me/warmbatch/) and move the budget slider to the right. The two sides converge when the cache holds enough prefixes. Open your own JSONL in the same tab or [download the standalone HTML](https://github.com/zupengwang/warmbatch/releases/download/v0.1.0/warmbatch.html) to run offline.

**Save comparison PNG** produces a shareable chart of simulated work using aggregate counts only. Review those figures before sharing.

For a remote machine, download the [single-file CLI](https://github.com/zupengwang/warmbatch/releases/download/v0.1.0/warmbatch.pyz) and run `python3 warmbatch.pyz demo --html replay.html`. For a Python project, install the release wheel or run `python -m pip install .` from this repository.

```sh
python -m pip install "warmbatch @ https://github.com/zupengwang/warmbatch/releases/download/v0.1.0/warmbatch-0.1.0-py3-none-any.whl"
warmbatch demo --html replay.html
```

The built-in example runs locally without a model, API key, or server.

```text
72 requests · 4,096 tokens · serial LRU estimate
Uncached input   34,844 → 10,124 tokens  (70.9% less)
Original order needs 9,952 tokens of capacity for the same reuse.
```

## Why did the cache miss?

Run `warmbatch demo --explain` or open **Why did the cache miss?** below the replay. On the built-in example, 24,720 tokens were seen earlier but lost to limited capacity in input order. The new order recovers all of them. Another 9,632 tokens have no earlier matching prefix and 492 belong to final blocks. Adding cache alone cannot eliminate those two costs in that order.

For a real file, `warmbatch plan requests.jsonl --cache-tokens 8192 --explain --json` returns counts under `by_input.before` and `by_input.after`, both aligned to original row indices. In Python, `p.before.explain(p.cache_tokens)` returns the input breakdown and `p.restore(p.after.explain(p.cache_tokens))` aligns the planned one. These counts classify simulated misses. They cannot diagnose live engine state.

## Use it with vLLM

Pass the **exact token IDs after chat templating**. Use the same block width as the engine and supply usable KV capacity in token slots per replica. The input rows below are vLLM token prompts.

```python
from warmbatch import plan

p = plan([r["prompt_token_ids"] for r in requests], cache_tokens=8192, block_size=16)
outputs = llm.generate(p.apply(requests), sampling_params)
answers = p.restore(outputs)

print(p.saved_tokens)            # Estimated prefill avoided
print(p.before.saturation)       # Smallest capacity reaching all original-order hits
print(p.before.cached(16384))    # Compare another feasible capacity without replanning
```

Use `p.apply` on any aligned list of sampling parameters, adapters or request metadata too. Pass `keys=[(model, adapter, tenant), ...]` to model separate sharing domains. Enforce isolation in the engine. Set `window=64` to reorder only within consecutive chunks of 64 input rows. Without `cache_tokens` the planner uses the smallest whole-block capacity that fits the longest input. A tie or a worse prediction preserves the original order.

[Full vLLM example](examples/vllm_batch.py) · [How the estimator works](ALGORITHM.md)

## Plan, run and restore JSONL

```sh
warmbatch plan examples/requests.jsonl --block-size 4 --cache-tokens 12 \
  --html report.html -o planned.jsonl
# Round-trip the requests themselves to check the map.
warmbatch restore planned.jsonl --map planned.jsonl.map.json -o roundtrip.jsonl
warmbatch verify examples/requests.jsonl roundtrip.jsonl
```

For inference, feed `planned.jsonl` to your runner, then pass its answers to `restore` in place of `planned.jsonl`. A positional map needs exactly one answer per execution slot, in order. **When results may arrive out of order**, add `--id-field custom_id` at planning time. Each request and response must carry the same unique top-level string or integer ID. Missing and duplicate IDs fail closed.

| Input | How to run |
| --- | --- |
| `{"prompt_token_ids":[1,2,3]}` | Default. The most faithful input for text-only inference. |
| `{"prompt":"..."}` | Add `--tokenizer /local/model` or `--bytes --cache-bytes 8192` for a rough UTF-8 comparison. |
| `{"body":{"messages":[...]}}` | Use a trusted local tokenizer directory. Plain text chat uses its generation template. |
| Extra domain field | `--key-field workspace_id` adds a top-level isolation key. |

For the optional tokenizer path, install `python -m pip install ".[tokenizer]"` in a checkout. Tokenization uses local files with remote code disabled. Both direct objects and a nested `body` are accepted. The CLI recognizes `model`, `cache_salt`, `adapter`, `lora`, `lora_request`, `tenant` and `tenant_id` as cache boundaries. For custom templates, multimodal hashes or vendor-specific processing, use a representative text-only dataset or a separate engine benchmark.

Without output flags, `plan` only prints an estimate. Use `--json` for automation. Record bytes are preserved apart from newline normalization. Existing destinations are never overwritten. Ordered files contain the original data. Maps contain positions and, with ID matching, unsalted ID digests. Both maps and prompt-free HTML reports may reveal sensitive patterns. Keep them private.

## Split work across replicas

A replica may receive many short cache hits while another recomputes long documents. Balance shards by estimated cold-cache work.

```python
from warmbatch import distribute

shards = distribute(p, workers=4, overhead=64)
jobs_by_worker = shards.apply(requests)
print(shards.prefill, shards.loads)
# After running one ordered batch on each independent replica
answers = shards.restore(outputs_by_worker)
```

`overhead` adds a fixed per-request penalty in token equivalents for a rough decode allowance. Replica speed, actual output length and queueing still matter. WarmBatch plans work locally and leaves execution to your runner.

```sh
warmbatch split examples/requests.jsonl --workers 2 --block-size 4 --cache-tokens 12 -o shard
cat shard.000.jsonl shard.001.jsonl > joined.jsonl
warmbatch restore joined.jsonl --map shard.map.json -o original.jsonl
```

Try [the CPU-only example](examples/replicas.py). On a skewed synthetic batch, the heaviest of four shards drops from 4,104 to 3,077 modeled uncached tokens. This is an estimate of work, with no claim about multi-GPU wall time.

## What to expect

On one RTX 3090, the **same 144 SQuAD-derived inputs** took 11.97 s shuffled, 5.49 s in lexicographic token order and 5.57 s with WarmBatch (medians of six runs per order, Qwen2.5-1.5B-Instruct, vLLM 0.28.0, 256 MiB KV, up to 8 generated tokens). The cache was deliberately constrained. The planner predicted 57,648 → 171,872 cached tokens. The engine reported median 58,800 → 171,872. The GPU time improvement is workload-specific.

[With the 7B model and automatically sized KV](https://zupix.me/warmbatch/#7b), the 176-request workload took **121.03 s shuffled → 50.61 s planned** (2.39×), with token sort at 50.21 s. Three cold-cache runs per order, Qwen2.5-7B-Instruct on the same GPU. The planned runs differed from the first shuffled run on 1–2 generated sequences each. With ample cache or already grouped requests, the planner kept the input order.

**Results may change.** We verified every submitted prompt token sequence after restoring order. Even with greedy decoding on the 1.5B model, 3–4 of 144 generated sequences differed per planned run from the first input-order run. Input-order repeats differed on 0–2. Check aligned outputs with `warmbatch verify baseline.jsonl restored.jsonl --field answer --json`. Exit codes are 0 for a match, 1 for drift and 2 for invalid input.

- Best fits include shuffled multi-question documents, evaluations with shared examples and repeated long templates on engines with prefix caching.
- Small gains are likely for unique prompts, generous caches, decode-heavy runs or already grouped data. A provider or scheduler can reorder the batch again.
- Preserve the order of dependent turns, streaming work and stateful tool calls. WarmBatch models serial, cold-start, full-block LRU reuse. It does not model live concurrency or predict provider billing.

[Reproduce the GPU trials and inspect every control](benchmarks/README.md) · [Contribute an anonymized result](https://github.com/zupengwang/warmbatch/issues/new?template=benchmark.yml) · [Contributing](CONTRIBUTING.md)

## License

[Apache-2.0](LICENSE). The repository includes aggregate measurements and numeric traces. Download model weights and SQuAD separately under their respective terms.
