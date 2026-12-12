"""Reproduce the WarmBatch experiment on one GPU. Never exports prompt text."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import random
import statistics
import sys
import time
from pathlib import Path

from warmbatch import __version__, plan

DEV_HASH = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
SYSTEM = "Answer the question using only the context. Reply with the shortest exact span."


def squad_examples(tokenizer, source, documents, questions, context_limit):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEV_HASH:
        raise ValueError("expected Stanford SQuAD v1.1 dev JSON (check the download)")
    examples = []
    for article in json.loads(raw)["data"]:
        paragraphs, choices = [], []
        for paragraph in article["paragraphs"]:
            candidate = "\n\n".join([*paragraphs, paragraph["context"]])
            if len(tokenizer.encode(candidate, add_special_tokens=False)) > context_limit:
                break
            paragraphs.append(paragraph["context"])
            choices.append(paragraph["qas"])
        # Take one question per paragraph per pass, preserving the file order.
        selected = [
            q["question"]
            for layer in itertools.zip_longest(*choices)
            for q in layer
            if q is not None
        ][:questions]
        if len(selected) < questions:
            continue
        prompt = "Context:\n" + "\n\n".join(paragraphs) + "\n\nQuestion: "
        for question in selected:
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt + question},
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            examples.append(tokenizer.encode(text, add_special_tokens=False))
        if len(examples) == documents * questions:
            return examples
    raise ValueError("too few articles meeting the requested shape")


def examples(args, tokenizer):
    rng = random.Random(args.seed)
    if args.workload in ("squad", "grouped"):
        if not args.squad:
            raise ValueError("--squad is required for a text run")
        rows = squad_examples(tokenizer, args.squad, args.documents, args.questions, args.context)
    else:

        def prefix():
            return [rng.randrange(100, 20000) for _ in range(args.context)]

        rows = []
        for _ in range(args.documents):
            base = prefix()
            for i in range(args.questions):
                tokens = prefix() if args.workload == "unique" else base
                rows.append([*tokens, 100 + i, 303, 304])
    if args.workload != "grouped":
        rng.shuffle(rows)
    return rows


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, required=True, help="local Qwen2.5 Instruct folder (1.5B or 7B)"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--squad", type=Path)
    p.add_argument(
        "--workload", choices=["squad", "grouped", "synthetic", "unique"], default="squad"
    )
    p.add_argument("--documents", type=int, default=24)
    p.add_argument("--questions", type=int, default=6)
    p.add_argument("--context", type=int, default=1536)
    p.add_argument(
        "--kv-mib", type=int, default=256, help="0 for vLLM automatic sizing at 90% GPU utilization"
    )
    p.add_argument(
        "--compiled", action="store_true", help="allow vLLM default compilation and CUDA graphs"
    )
    p.add_argument("--decode", type=int, default=8)
    p.add_argument("--seqs", type=int, default=4)
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--disable-apc", action="store_true", help="negative control")
    args = p.parse_args()
    if args.kv_mib < 0:
        p.error("kv-mib cannot be negative")
    for key in ("documents", "questions", "context", "decode", "seqs", "runs"):
        if getattr(args, key) < 1:
            p.error(f"{key} must be positive")
    if args.out.exists():
        p.error("choose a fresh output path")
    return args


def main():
    args = options()
    import torch
    from vllm import LLM, SamplingParams

    model_cfg = json.loads((args.model / "config.json").read_text())
    architecture = (
        model_cfg["model_type"],
        model_cfg["hidden_size"],
        model_cfg["num_hidden_layers"],
        model_cfg["num_key_value_heads"],
        model_cfg["num_attention_heads"],
    )
    models = {
        ("qwen2", 1536, 28, 2, 12): "Qwen/Qwen2.5-1.5B-Instruct",
        ("qwen2", 3584, 28, 4, 28): "Qwen/Qwen2.5-7B-Instruct",
    }
    if architecture not in models:
        raise ValueError("this recipe expects Qwen2.5-1.5B-Instruct or Qwen2.5-7B-Instruct")
    b = 16
    config = {
        "enable_prefix_caching": not args.disable_apc,
        "kv_cache_memory_bytes": args.kv_mib * 1024**2 or None,
        "max_num_batched_tokens": 4096 if args.context <= 2400 else 8192,
        "max_num_seqs": args.seqs,
        "max_model_len": max(3072, args.context + 640),
        "block_size": b,
        "enforce_eager": not args.compiled,
        "gpu_memory_utilization": 0.60 if args.kv_mib else 0.9,
        "disable_log_stats": False,
        "seed": args.seed,
        "dtype": "bfloat16",
    }
    llm = LLM(model=str(args.model), **config)
    sp = SamplingParams(temperature=0, max_tokens=args.decode, detokenize=False)
    rows = examples(args, llm.get_tokenizer())
    if max(map(len, rows)) + args.decode > config["max_model_len"]:
        raise ValueError("context plus generation exceeds the configured input limit")
    blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
    if not blocks:
        raise RuntimeError("vLLM did not report a block budget")
    if args.kv_mib:
        # K and V, layers, KV heads, head dimension, BF16 bytes.
        block_bytes = 2 * 28 * model_cfg["num_key_value_heads"] * 128 * 2 * b
        if blocks != config["kv_cache_memory_bytes"] // block_bytes:
            raise RuntimeError("unexpected KV cache layout, check your vLLM version")
    # vLLM reserves one null block.
    capacity = (blocks - 1) * b
    opts = {"cache_tokens": capacity, "block_size": b, "window": args.window}
    proposal = plan(rows, **opts)
    orders = {
        "input": list(range(len(rows))),
        "sort": sorted(range(len(rows)), key=rows.__getitem__),
        "warmbatch": list(proposal.order),
    }
    report = {
        "schema": 1,
        "warmbatch": __version__,
        "python": sys.version.split()[0],
        "packages": {k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers")},
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "model": models[architecture],
        "config": config,
        "case": {k: v for k, v in vars(args).items() if k not in ("model", "squad", "out")},
        "input_sha256": fingerprint(rows),
        "lengths": list(map(len, rows)),
        "input_tokens": sum(map(len, rows)),
        "orders": orders,
        "prediction": {
            "capacity": capacity,
            "cached_before": proposal.before.cached(capacity),
            "cached_after": proposal.after.cached(capacity),
            "saturation_before": proposal.before.saturation,
            "saturation_after": proposal.after.saturation,
        },
        "trials": [],
    }
    print("setup", report["case"], report["prediction"], report["input_tokens"], flush=True)
    payloads = [{"prompt_token_ids": r} for r in rows]
    llm.generate(payloads[:8], sp, use_tqdm=False)
    schedule = list(itertools.permutations(orders))
    baseline = None
    for repeat in range(args.runs):
        for name in schedule[repeat % len(schedule)]:
            if not args.disable_apc and not llm.reset_prefix_cache():
                raise RuntimeError("engine did not confirm a cold prefix cache")
            t = time.perf_counter()
            if name == "warmbatch":
                order = list(plan(rows, **opts).order)
            elif name == "sort":
                order = sorted(range(len(rows)), key=rows.__getitem__)
            else:
                order = list(range(len(rows)))
            batch = [payloads[i] for i in order]
            t1 = time.perf_counter()
            outputs = llm.generate(batch, sp, use_tqdm=False)
            t2 = time.perf_counter()
            original = [None] * len(rows)
            for i, result in zip(order, outputs, strict=True):
                original[i] = result
            t3 = time.perf_counter()
            if order != orders[name] or any(
                list(result.prompt_token_ids) != row
                for row, result in zip(rows, original, strict=True)
            ):
                raise RuntimeError("request identity check failed")
            answer = [list(r.outputs[0].token_ids) for r in original]
            if baseline is None:
                if name != "input":
                    raise RuntimeError("expected input first")
                baseline = answer
            hits = [r.num_cached_tokens for r in original]
            if any(
                type(h) is not int or h < 0 or h > len(row)
                for h, row in zip(hits, rows, strict=True)
            ):
                raise RuntimeError("engine did not report valid cache counts")
            trial = {
                "repeat": repeat,
                "name": name,
                "elapsed_s": round(t3 - t, 6),
                "plan_s": round(t1 - t, 6),
                "generate_s": round(t2 - t1, 6),
                "restore_s": round(t3 - t2, 6),
                "cached": sum(hits),
                "hits_by_input": hits,
                "output_tokens": sum(map(len, answer)),
                "output_sha256": fingerprint(answer),
                "match_first_input_run": sum(a == e for a, e in zip(answer, baseline, strict=True)),
            }
            report["trials"].append(trial)
            print(
                repeat,
                name,
                trial["elapsed_s"],
                sum(hits),
                trial["match_first_input_run"],
                flush=True,
            )
    report["medians"] = {
        name: {
            k: statistics.median(t[k] for t in report["trials"] if t["name"] == name)
            for k in ("elapsed_s", "plan_s", "generate_s", "cached", "match_first_input_run")
        }
        for name in orders
    }
    print(report["medians"], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
