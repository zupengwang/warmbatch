# WarmBatch

**离线推理之前，先算算换个执行顺序能省下多少重复计算。**

[在线演示](https://zupix.me/warmbatch/#zh) · [English](README.md) · [下载](https://github.com/zupengwang/warmbatch/releases/latest) · [实测数据](benchmarks/README.md) · [Agent Skill](skills/warmbatch/SKILL.md)

[![144 条打乱顺序的 SQuAD 请求，单张 RTX 3090，原序 11.97 秒，WarmBatch 5.57 秒，普通排序 5.49 秒。](docs/preview.svg)](https://zupix.me/warmbatch/#zh)

假设有 24 篇文档，每篇要回答 6 个问题。把问题全部打乱，同一篇文档可能要重复读好几次。让相关问题挨着执行，推理引擎就有机会在缓存被淘汰前复用公共前缀。WarmBatch 先估算是否值得重排，再生成新顺序，并把结果还原到输入行。

**普通排序也能做到吗？** 可以。本项目的主测试中，按整段 token 做字典序排序还略快。WarmBatch 额外提供未命中归因、缓存容量曲线、重排窗口、缓存隔离键、可逆 JSONL 和独立推理副本分片。核心功能只需要 Python 3.10+ 标准库。

## 不用 GPU 就能试

打开[交互演示](https://zupix.me/warmbatch/#zh)，把缓存滑块拖到最右边。只要缓存能容纳需要的前缀，原序和重排的差距就会消失。页面支持在浏览器内分析自己的 JSONL，也可[下载单文件 HTML](https://github.com/zupengwang/warmbatch/releases/download/v0.1.0/warmbatch.html) 后断网使用。

点击“保存对比图 PNG”，可在浏览器内生成一张只含模拟汇总数字的图片。请在分享前确认这些数字可以公开。

远程机器可下载[单文件 CLI](https://github.com/zupengwang/warmbatch/releases/download/v0.1.0/warmbatch.pyz)，直接运行 `python3 warmbatch.pyz demo --html replay.html`。要在项目里调用 Python 接口，可在仓库目录执行 `python -m pip install .`，或安装发布的 wheel。

```sh
python -m pip install "warmbatch @ https://github.com/zupengwang/warmbatch/releases/download/v0.1.0/warmbatch-0.1.0-py3-none-any.whl"
warmbatch demo --html replay.html
```

内置示例有 72 条合成请求。4,096 个缓存槽位下，串行模拟的待计算输入从 34,844 个 token 降到 10,124 个。原序需要 9,952 个槽位才能达到同等复用量。这个比例仅描述模拟的预填充工作量。

## 为什么没命中缓存？

运行 `warmbatch demo --explain` 或展开回放下方的“为什么没命中缓存？”。内置示例中，原序有 24,720 个 token 曾经出现、后被容量限制淘汰，重排后全部找回。另有 9,632 个 token 没有匹配过的前缀，492 个属于必须计算的末块。保持原序时，单纯扩容无法省掉后两类计算。

对自己的数据运行 `warmbatch plan requests.jsonl --cache-tokens 8192 --explain --json`，返回的 `by_input.before` 和 `by_input.after` 都按原始行号对齐。Python 中分别调用 `p.before.explain(p.cache_tokens)` 和 `p.restore(p.after.explain(p.cache_tokens))`。这些数字描述串行模拟中的未命中原因，实际引擎行为仍需单独验证。

## 接入 vLLM

使用**套好对话模板之后的最终 token ID**。块大小与推理引擎保持一致，容量单位为每个副本可用的 KV token 槽位。下面的 `requests` 是 vLLM 的 token 请求列表。

```python
from warmbatch import plan

p = plan([r["prompt_token_ids"] for r in requests], cache_tokens=8192, block_size=16)
outputs = llm.generate(p.apply(requests), sampling_params)
answers = p.restore(outputs)

print(p.saved_tokens)            # 预计少算的输入 token
print(p.before.saturation)       # 原序达到最高复用量的最小模拟容量
print(p.before.cached(16384))    # 换个容量看预测命中量
```

每条请求有单独的采样参数、适配器或元数据时，记得对相应列表也调用 `p.apply`。可用 `keys=[(model, adapter, tenant), ...]` 区分缓存域，实际隔离仍由推理引擎执行。指定 `window=64` 后，每连续 64 条请求只能在组内移动。省略 `cache_tokens` 会按能容纳最长输入的最小整块容量估算。预计没有收益时保留原序。

[完整接入示例](examples/vllm_batch.py) · [算法和假设](ALGORITHM.md)

## 重排与恢复

```sh
warmbatch plan examples/requests.jsonl --block-size 4 --cache-tokens 12 \
  --html report.html -o planned.jsonl
warmbatch restore planned.jsonl --map planned.jsonl.map.json -o roundtrip.jsonl
warmbatch verify examples/requests.jsonl roundtrip.jsonl
```

上面直接用请求文件验证往返一致性。实际运行时，将 `planned.jsonl` 送入推理程序，再把生成的结果文件交给 `restore`。默认每个执行位置必须按序返回一条 JSON 结果。**接口乱序返回时**，规划阶段加 `--id-field custom_id`，请求和响应都保留相同的顶层唯一字符串或整数 ID，重复或缺失会报错。

| 数据类型 | 用法 |
| --- | --- |
| `{"prompt_token_ids":[1,2,3]}` | 默认模式，适用于已完成分词的纯文本推理。 |
| `{"prompt":"..."}` | 加 `--tokenizer /local/model`，或用 `--bytes --cache-bytes 8192` 按 UTF-8 字节粗估。 |
| `{"body":{"messages":[...]}}` | 使用可信本地分词器的对话模板，支持纯文本消息。 |
| 额外缓存隔离字段 | `--key-field workspace_id`，按顶层字段划分共享范围。 |

可选分词功能在源码目录安装 `python -m pip install ".[tokenizer]"`，仅读取本地文件并禁用远程代码。支持直接请求和嵌套 `body`。自动区分 `model`、`cache_salt`、`adapter`、`lora`、`lora_request`、`tenant`、`tenant_id`。自定义模板请直接提供最终 token 序列。多模态、服务商特殊前处理等场景应单独实测。

不指定输出选项时只打印估算，`--json` 可供脚本调用。除统一换行符外保留记录原字节，不覆盖已有文件。重排文件含原始数据，索引含排列及可选的无盐 ID 摘要。HTML 省略原文，但仍暴露输入长度、顺序和共享关系，请按敏感数据保管。

## 多副本分片

按行均分容易把昂贵的冷请求集中到同一副本。可以按每个副本从空缓存开始所需的预填充量来均衡。

```python
from warmbatch import distribute

shards = distribute(p, workers=4, overhead=64)
jobs_by_worker = shards.apply(requests)
print(shards.prefill, shards.loads)
# 各副本独立按序完成后
answers = shards.restore(outputs_by_worker)
```

`overhead` 为每条请求增加固定的等价 token 成本，可粗略计入解码开销。调度器只生成计划，不启动推理。运行 [CPU 示例](examples/replicas.py)，可看到 4 个分片中最重一份的模拟预填充量从 4,104 降至 3,077 个 token。多卡实际耗时仍受输出长度、硬件和排队影响。

```sh
warmbatch split examples/requests.jsonl --workers 2 --block-size 4 --cache-tokens 12 -o shard
cat shard.000.jsonl shard.001.jsonl > joined.jsonl
warmbatch restore joined.jsonl --map shard.map.json -o original.jsonl
```

## 实测和局限

单张 RTX 3090，Qwen2.5-1.5B-Instruct，vLLM 0.28.0。主测试将 KV 缓存限制在 256 MiB，每条最多生成 8 个 token。相同的 144 条 SQuAD 派生请求，每种顺序清空缓存测 6 轮。中位耗时分别为打乱顺序 **11.97 秒**、普通 token 字典序排序 **5.49 秒**、WarmBatch **5.57 秒**。模拟命中量从 57,648 提升到 171,872，实测中位命中量从 58,800 提升到 171,872。

[切换到 7B 实测](https://zupix.me/warmbatch/#zh-7b)。同一张卡，Qwen2.5-7B-Instruct，vLLM 自动分配 KV 缓存，176 条请求，每种顺序测 3 轮。中位耗时从打乱顺序的 **121.03 秒降到 50.61 秒**（2.39 倍），普通排序为 50.21 秒。以首轮原序为基准，每轮重排有 1–2 条生成结果不同。在缓存充足和已分组的两组对照中，规划器保留了输入顺序。

**输入不变，输出仍可能改变。** 所有送入模型的 token 序列均已逐条校验。在 1.5B 主测试中，即使贪心解码，相对首轮原序结果，每轮重排仍有 3–4 条输出不同，原序复跑也有 0–2 条不同。可用 `warmbatch verify baseline.jsonl restored.jsonl --field answer --json` 核对。退出码 0 表示一致，1 表示有变化，2 表示输入有误。

- 适合共享长文档的问答、带共同示例的评测、重复模板的批量推理。需要引擎开启前缀缓存并基本按提交顺序执行。
- 无共享前缀、缓存充足、解码占比高或已分组的输入，收益可能很小。第三方批量服务可能再次调整顺序。
- 有依赖的对话轮次、流式推理和有状态的工具调用请保持原序。串行 LRU 模拟忽略并发固定块、解码和实际引擎特有策略，不能直接推算账单或耗时。

[复现实验与对照数据](benchmarks/README.md) · [提交匿名实测](https://github.com/zupengwang/warmbatch/issues/new?template=benchmark.yml) · [参与贡献](CONTRIBUTING.md)

代码采用 [Apache-2.0](LICENSE)。仓库只附带数值轨迹和测量结果，模型及 SQuAD 需要按各自条款另行获取。
