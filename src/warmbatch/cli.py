"""Command-line interface for WarmBatch."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import __version__, distribute, plan
from .files import Record, inputs, lines, manifest, parse, read_records, restore, write_new
from .report import render, summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warmbatch", description="Plan prefix-friendly LLM batches."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="simulate a built-in, shuffled document workload")
    order = commands.add_parser("plan", help="estimate first, optionally write reordered JSONL")
    split = commands.add_parser(
        "split", help="balance cold-cache prefill across independent replicas"
    )
    split.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="prefix for PREFIX.000.jsonl, ... and PREFIX.map.json",
    )
    split.add_argument("--workers", type=int, required=True, help="number of independent caches")
    split.add_argument(
        "--overhead", type=int, default=0, help="optional per-request cost in token equivalents"
    )
    order.add_argument(
        "-o", "--output", type=Path, help="new JSONL path, also writes FILE.map.json"
    )
    for cmd in (order, split):
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--key-field", help="extra top-level cache domain field")
        cmd.add_argument("--id-field", help="use unique top-level IDs to rejoin unordered outputs")
        modes = cmd.add_mutually_exclusive_group()
        modes.add_argument(
            "--tokenizer", type=Path, help="trusted local Hugging Face tokenizer folder"
        )
        modes.add_argument(
            "--bytes", action="store_true", help="approximate using raw UTF-8 prompt bytes"
        )
    for cmd in (demo, order, split):
        cmd.add_argument(
            "--block-size", type=int, default=16, help="cache block width (default 16)"
        )
        cmd.add_argument("--window", type=int, help="reorder only within disjoint N-row chunks")
        if cmd is not split:
            cmd.add_argument(
                "--html", type=Path, help="write a new standalone, prompt-free HTML replay"
            )
            cmd.add_argument(
                "--explain",
                action="store_true",
                help="break down modeled misses, with per-input-row counts in --json",
            )
        cmd.add_argument("--json", action="store_true", help="print machine-readable estimates")
        budget = cmd.add_mutually_exclusive_group()
        budget.add_argument(
            "--cache-tokens", type=int, help="KV slots, default fits longest request"
        )
        if cmd is not demo:
            budget.add_argument("--cache-bytes", type=int, help="input byte budget in --bytes mode")
    undo = commands.add_parser("restore", help="put result JSONL back into original order")
    undo.add_argument("input", type=Path)
    undo.add_argument("--map", required=True, type=Path)
    undo.add_argument("-o", "--output", required=True, type=Path)
    compare = commands.add_parser("verify", help="compare two aligned JSONL files, exit 1 on drift")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--field", help="only compare this top-level field")
    compare.add_argument("--json", action="store_true")
    return parser


def demo_rows() -> list[list[int]]:
    rows = [
        [7] * 32 + [doc + 20] * (640 + 64 * (doc % 4)) + [200 + q] * (15 + q)
        for doc in range(12)
        for q in range(6)
    ]
    random.Random(42).shuffle(rows)
    return rows


def _verify(args: argparse.Namespace) -> int:
    left, right = read_records(args.reference), read_records(args.candidate)
    if len(left) != len(right):
        raise ValueError("files have different row counts")

    def value(record: Record) -> str:
        field = args.field
        if field is not None and field not in record.value:
            raise ValueError(f"missing field {field!r}")
        data = record.value if field is None else record.value[field]
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    changed = [
        i for i, (a, b) in enumerate(zip(left, right, strict=True), 1) if value(a) != value(b)
    ]
    if args.json:
        print(json.dumps({"rows": len(left), "changed": len(changed), "lines": changed}))
    else:
        print(f"{len(left) - len(changed)}/{len(left)} results match")
        if changed:
            print("First changed lines:", ", ".join(map(str, changed[:10])))
    return int(bool(changed))


def _print_summary(stats: dict[str, Any]) -> None:
    unit = stats["unit"]
    a, b = stats["prefill_before"], stats["prefill_after"]
    print(f"{stats['requests']:,} requests · {stats['capacity']:,} {unit} · serial LRU estimate")
    print(f"Uncached input   {a:,} → {b:,} {unit}  ({(a - b) / a:.1%} less)")
    equivalent = stats["original_capacity_for_same_hits"]
    if equivalent is not None and equivalent > stats["capacity"]:
        print(f"Original order needs {equivalent:,} {unit} of capacity for the same reuse.")
    if a == b:
        print("Keeping the input order. No estimated improvement at this budget.")
    if unit == "bytes":
        print("UTF-8 proxy only. Token boundaries and KV memory sizes differ.")


def _run(args: argparse.Namespace) -> int:
    if args.action == "verify":
        return _verify(args)
    if args.action == "restore":
        mapping = parse(args.map.read_bytes(), "map")
        records = restore(read_records(args.input), mapping)
        write_new([(args.output, lines(records))])
        print(f"Restored {len(records)} rows.")
        return 0
    records = []
    byte_mode = args.action != "demo" and args.bytes
    if args.action == "demo":
        result = plan(
            demo_rows(),
            cache_tokens=4096 if args.cache_tokens is None else args.cache_tokens,
            block_size=args.block_size,
            window=args.window,
        )
    else:
        if (byte_mode and args.cache_tokens is not None) or (
            not byte_mode and args.cache_bytes is not None
        ):
            raise ValueError("use --cache-bytes with --bytes, otherwise use --cache-tokens")
        if args.id_field is not None and args.output is None:
            raise ValueError("--id-field requires -o to write the ID map")
        records = read_records(args.input)
        rows, keys = inputs(
            records, byte_mode=byte_mode, tokenizer=args.tokenizer, key=args.key_field
        )
        result = plan(
            rows,
            keys=keys,
            cache_tokens=args.cache_bytes if byte_mode else args.cache_tokens,
            block_size=args.block_size,
            window=args.window,
        )
    artifacts: list[tuple[Path, bytes]] = []
    if args.action == "split":
        shards = distribute(result, args.workers, overhead=args.overhead)
        width = max(3, len(str(args.workers - 1)))
        artifacts.append(
            (Path(str(args.output) + ".map.json"), manifest(records, shards.order, args.id_field))
        )
        for i, batch in enumerate(shards.apply(records)):
            artifacts.append((Path(f"{args.output}.{i:0{width}d}.jsonl"), lines(batch)))
        write_new(artifacts)
        unit = "bytes" if byte_mode else "tokens"
        if args.json:
            print(
                json.dumps(
                    {
                        "unit": unit,
                        "workers": args.workers,
                        "capacity_per_worker": result.cache_tokens,
                        "prefill": shards.prefill,
                        "overhead": args.overhead,
                        "loads": shards.loads,
                        "rows": list(map(len, shards.indices)),
                    }
                )
            )
        else:
            print(f"{args.workers} cold replicas · serial LRU estimate in {unit}")
            for i, cost in enumerate(shards.prefill):
                print(
                    f"{artifacts[i + 1][0]}  {len(shards.indices[i])} rows  {cost:,} uncached  {shards.loads[i]:,} modeled load"
                )
            print(f"Wrote {artifacts[0][0]}. Join results in file order unless using IDs.")
        return 0
    if args.action == "plan" and args.output is not None:
        artifacts.extend(
            [
                (
                    Path(str(args.output) + ".map.json"),
                    manifest(records, result.order, args.id_field),
                ),
                (args.output, lines(result.apply(records))),
            ]
        )
    if args.html is not None:
        artifacts.append((args.html, render(result, byte_mode=byte_mode).encode("utf-8")))
    write_new(artifacts)
    stats = summary(result, byte_mode=byte_mode)
    if args.explain:
        stats["by_input"] = {
            "before": [asdict(item) for item in result.before.explain(result.cache_tokens)],
            "after": [
                asdict(item) for item in result.restore(result.after.explain(result.cache_tokens))
            ],
        }
    if args.json:
        print(json.dumps(stats))
    else:
        _print_summary(stats)
        if args.explain:
            print(f"Serial model ({stats['unit']})    input → planned")
            for key, label in (
                ("cached", "Cached"),
                ("evicted", "Lost to capacity"),
                ("unseen", "No earlier prefix"),
                ("tail", "Final block"),
            ):
                a, b = (sum(row[key] for row in rows) for rows in stats["by_input"].values())
                print(f"{label:20} {a:>10,} → {b:,}")
        for path, _ in artifacts:
            print(f"Wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError) as exc:
        print(f"warmbatch: {exc}", file=sys.stderr)
        return 2
