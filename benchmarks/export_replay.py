"""Produce the public demo's numeric SQuAD trace from the pinned input recipe."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run import examples, fingerprint

from warmbatch import plan
from warmbatch.report import payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--squad", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    data = json.loads((Path(__file__).parent / "results" / "squad.json").read_text())
    tok = AutoTokenizer.from_pretrained(
        str(args.model), local_files_only=True, trust_remote_code=False
    )
    rows = examples(SimpleNamespace(**data["case"], squad=args.squad), tok)
    if fingerprint(rows) != data["input_sha256"]:
        raise ValueError("input fingerprint does not match the GPU run")
    p = plan(rows, cache_tokens=data["prediction"]["capacity"])
    if list(p.order) != data["orders"]["warmbatch"]:
        raise ValueError("order does not match the GPU run")
    with args.out.open("x") as f:
        json.dump(payload(p), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
