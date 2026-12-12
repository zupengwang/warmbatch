"""Reconstruct and verify the public inputs using a local tokenizer, without a GPU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run import examples, fingerprint

from warmbatch import plan
from warmbatch.report import payload

RESULTS = Path(__file__).parent / "results"
REPLAYS = {"squad": "replay.json", "auto7b": "replay7b.json"}


def reconstruct(path, squad, tokenizer):
    data = json.loads(path.read_text())
    rows = examples(SimpleNamespace(**data["case"], squad=squad), tokenizer)
    if fingerprint(rows) != data["input_sha256"] or list(map(len, rows)) != data["lengths"]:
        raise ValueError(f"{path.stem}: input fingerprint or lengths differ from the GPU run")
    capacity = data["prediction"]["capacity"]
    p = plan(
        rows,
        cache_tokens=capacity,
        block_size=data["config"]["block_size"],
        window=data["case"]["window"],
    )
    indices = list(range(len(rows)))
    orders = {
        "input": indices,
        "sort": sorted(indices, key=rows.__getitem__),
        "warmbatch": list(p.order),
    }
    if orders != data["orders"] or p.restore(p.apply(rows)) != rows:
        raise ValueError(f"{path.stem}: order or round trip differs from the GPU run")
    for side, trace in (("before", p.before), ("after", p.after)):
        expected = data["prediction"]
        if (
            trace.cached(capacity) != expected["cached_" + side]
            or trace.saturation != expected["saturation_" + side]
        ):
            raise ValueError(f"{path.stem}: {side} prediction differs from the GPU run")
    print(f"{path.stem}: verified {len(rows)} rows, all three orders and both predictions")
    return json.dumps(payload(p), separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--squad", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="write a new replay instead of comparing it")
    parser.add_argument("--case", choices=[*REPLAYS, "all-1.5b"], default="squad")
    args = parser.parse_args()
    if args.case == "all-1.5b" and args.out:
        parser.error("select a single case with --out")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(args.model), local_files_only=True, trust_remote_code=False
    )
    paths = (
        [
            p
            for p in sorted(RESULTS.glob("*.json"))
            if p.stem != "auto7b" and not p.stem.startswith("replay")
        ]
        if args.case == "all-1.5b"
        else [RESULTS / f"{args.case}.json"]
    )
    for path in paths:
        trace = reconstruct(path, args.squad, tok)
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(trace)
        elif path.stem in REPLAYS and trace != (RESULTS / REPLAYS[path.stem]).read_text():
            raise ValueError(f"{path.stem}: committed replay differs from the reconstructed trace")


if __name__ == "__main__":
    main()
