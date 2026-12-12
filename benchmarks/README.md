# Does a different batch order help on a real GPU?

We tested three submission orders on one 24 GB RTX 3090, starting each timed generation with an empty prefix cache. All three orders carry identical inputs. The largest gain here comes from **bringing related requests together**. A plain lexicographic token sort was slightly faster than WarmBatch on both shuffled SQuAD examples. Use it as a baseline.

[Try the 1.5B replay](https://zupengwang.github.io/warmbatch/) · [Try the 7B replay](https://zupengwang.github.io/warmbatch/#7b) · [Read the model assumptions](../ALGORITHM.md)

## All 81 timed runs

Each cell in the time columns is the **median elapsed time in seconds** for that order. The ratio is input time divided by WarmBatch time. The last column is the median count of cached prompt tokens reported by the engine for those two orders. Follow the case links for individual trials, including planning cost, generation time, output digests and cache counts by original input index.

| Case | Rows | Runs per order | Input | Token sort | WarmBatch | Ratio | Engine hits, input → planned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1.5B, shuffled, 256 MiB KV](results/squad.json) | 144 | 6 | 11.974 | 5.493 | 5.566 | 2.151× | 58,800 → 171,872 |
| [7B, shuffled, auto KV](results/auto7b.json) | 176 | 3 | 121.032 | 50.205 | 50.609 | 2.392× | 238,576 → 505,232 |
| [1.5B, second shuffle](results/second-seed.json) | 144 | 3 | 12.430 | 5.436 | 5.564 | 2.234× | 48,272 → 171,872 |
| [Roomy cache, 1,536 MiB](results/roomy.json) | 144 | 3 | 6.076 | 5.674 | 5.941 | 1.023× | 171,872 → 171,872 |
| [Already grouped](results/grouped.json) | 144 | 3 | 5.704 | 5.614 | 5.682 | 1.004× | 171,872 → 171,872 |
| [Unique random prefixes](results/unique.json) | 48 | 3 | 3.189 | 3.195 | 3.203 | 0.996× | 0 → 0 |
| [Prefix caching off](results/noapc.json) | 48 | 3 | 3.720 | 3.691 | 3.790 | 0.982× | 0 → 0 |
| [Synthetic, longer decode](results/longdecode.json) | 64 | 3 | 18.279 | 16.188 | 16.620 | 1.100× | 20,752 → 49,152 |

The last six rows use the 1.5B model. WarmBatch retained the input order for the roomy, grouped and unique controls. Small differences there include ordinary run-to-run variation and planning cost. The estimator assumes prefix caching even in the deliberately disabled control. The longer-decode case uses repeated random prefixes and up to 48 output tokens. Its input shape also differs, so it does not isolate decode length. Three repeats are a check on gross effects, insufficient for ranking small differences.

## Estimated reuse and measured counters

The [simulator](../src/warmbatch/core.py) prices serial, cold-start, full-block LRU reuse. Its curve omits generated KV, simultaneous in-flight requests, engine-specific allocations and scheduling. Moving the demo slider recomputes a **simulation**. Only the fixed timing bars above the slider are wall-clock measurements.

| Case | Input tokens | Modeled capacity in tokens | Predicted hits, input → planned | Input saturation | Planned saturation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1.5B trace](results/replay.json) | 209,486 | 9,344 | 57,648 → 171,872 | 37,248 | 1,584 |
| [7B trace](results/replay7b.json) | 676,910 | 87,824 | 238,832 → 505,232 | 172,144 | 4,016 |

Saturation is the smallest simulated capacity that reaches all hits for a fixed order. The minimum tested by the simulator fits one longest input. A real engine needs headroom for concurrency and decoding. The 1.5B test deliberately creates pressure with a small KV pool. The 7B test lets vLLM size it automatically. Both use long shared documents and short answers. Neither is representative of all chat, RAG or provider workloads.

## Identity and answer drift

For every trial, the runner restored results by position and compared every returned prompt token ID sequence with the original. All matched. It also compared each generated token sequence to the **first input-order generation** in that case.

| Case | Different outputs in input runs | In token-sort runs | In WarmBatch runs |
| --- | ---: | ---: | ---: |
| 1.5B, shuffled | 0–2 of 144 | 1–2 of 144 | 3–4 of 144 |
| 7B, shuffled | 0–1 of 176 | 0 of 176 | 1–2 of 176 |

Greedy generation can change across runs and batch shapes. These are exact sequence differences, with no judgment about answer quality. This experiment does not evaluate SQuAD accuracy. Compare outputs on your own metric before adopting any scheduling change. For an exact field comparison use `warmbatch verify input-order.jsonl restored.jsonl --field answer`.

## Protocol

- **Runtime.** Linux, Python 3.12.13, vLLM 0.28.0, Torch 2.13.0, CUDA 13.0, Transformers 5.19.0. BF16, one GPU, block size 16, temperature 0, detokenization disabled, at most 8 output tokens unless overridden. See the [vLLM caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/).
- **Data.** Use the [Stanford SQuAD 1.1 development split](https://rajpurkar.github.io/SQuAD-explorer/) with the SHA-256 below. Take the first eligible articles in file order. Append whole paragraphs until the next exceeds the token limit. Choose questions round-robin across those paragraphs, then render the model's chat template with the document followed by the question. The 1.5B workload uses 24 documents × 6 questions and a 1,536-token document limit. The 7B workload uses 44 × 4 and a 3,968-token limit. Shuffle once with Python's seeded RNG (42 by default). The grouped control skips shuffling. Synthetic cases draw random token IDs from 100 through 19,999.
- **Engine.** The 1.5B default uses eager execution, at most four sequences, 4,096 batched tokens and a 3,072-token model length. The 7B case allows compilation and CUDA graphs, eight sequences, 8,192 batched tokens and a 4,608-token model length, with GPU memory utilization set to 0.9. Modeled capacity equals the engine's GPU block count minus one reserved null block, times 16.
- **Orders.** Input, ascending lexicographic sort by full token sequence, and WarmBatch with a full-batch window. After an untimed warmup on the first eight rows, iterate over the six permutations of the three method names. Only the six-repeat case is fully counterbalanced. Three-repeat cases use the first three permutations. Reset the engine's prefix cache before each timed generation when caching is enabled and require reset success.
- **Timing.** Include fresh planning or sorting, constructing the ordered batch, synchronous `LLM.generate` and restoring positions. Exclude loading, tokenizer work, warmup, cache reset and post-run verification. Timing used the development planner during the first release cycle, before later replica bookkeeping. The release planner's input fingerprints, orders, predicted counters and saturation values can be checked against all eight runs below. Timing can vary with engine, drivers, clocks and other loads.

## Verify from a checkout

Install the package with Python 3.10+ in a clean environment. No GPU, model or network access is required for these checks once installed.

```sh
python -m pip install .
python scripts/check_results.py
python scripts/build_site.py --check
python scripts/build_preview.py --check
```

To reconstruct the actual workloads, obtain local copies of [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) under their own terms. Only tokenizer files are needed for reconstruction. Set the model paths below. The scripts check the input hash, catching template and tokenization differences.

```sh
mkdir -p local
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o local/dev-v1.1.json
echo '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9  local/dev-v1.1.json' | sha256sum -c -
SMALL=/path/to/Qwen2.5-1.5B-Instruct
LARGE=/path/to/Qwen2.5-7B-Instruct
python -m pip install 'transformers==5.19.0'
python benchmarks/export_replay.py --model "$SMALL" --squad local/dev-v1.1.json --case all-1.5b
python benchmarks/export_replay.py --model "$LARGE" --squad local/dev-v1.1.json --case auto7b
```

## Repeat the GPU trials

Use a dedicated, idle GPU with the matching vLLM, Torch and CUDA environment. Select the device with `CUDA_VISIBLE_DEVICES` as appropriate. Each invocation initializes an engine and refuses to overwrite the target file. Automatic KV capacity can vary by machine.

```sh
python benchmarks/run.py --model "$SMALL" --squad local/dev-v1.1.json --out local/squad.json
python benchmarks/run.py --model "$LARGE" --squad local/dev-v1.1.json --out local/auto7b.json \
  --documents 44 --questions 4 --context 3968 --kv-mib 0 --compiled --seqs 8 --runs 3
```

For each control, repeat the first command with a fresh output path and append the following flags.

| Case | Additional flags |
| --- | --- |
| Second shuffle | `--seed 73 --runs 3` |
| Roomy cache | `--kv-mib 1536 --runs 3` |
| Already grouped | `--workload grouped --runs 3` |
| Unique | `--workload unique --documents 12 --questions 4 --context 1024 --runs 3 --decode 2` |
| Prefix caching off | `--disable-apc --documents 12 --questions 4 --context 1024 --runs 3` |
| Longer decode | `--workload synthetic --documents 16 --questions 4 --context 1024 --runs 3 --decode 48` |

The repository contains numeric traces, aggregate counts, permutations and hashes. It distributes no model weights, dataset text or generated answers. For a different workload, share a [sanitized result](https://github.com/zupengwang/warmbatch/issues/new?template=benchmark.yml) including negative outcomes.
