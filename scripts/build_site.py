"""Generate a standalone GitHub Pages demo from recorded numeric data only."""

import argparse
import json
import statistics
from pathlib import Path

from warmbatch.report import _page

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


def site():
    replay = json.loads((RESULTS / "replay.json").read_text())
    record = json.loads((RESULTS / "squad.json").read_text())
    assert replay["order"] == record["orders"]["warmbatch"]
    assert replay["lengths"] == record["lengths"]
    assert replay["total"] == record["input_tokens"]
    assert replay["capacity"] == record["prediction"]["capacity"]
    replay["benchmark"] = {
        name: statistics.median(t["elapsed_s"] for t in record["trials"] if t["name"] == name)
        for name in ("input", "warmbatch", "sort")
    }
    return _page(replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = ROOT / "docs" / "index.html"
    content = site().encode("utf-8")
    if args.check:
        if dest.read_bytes() != content:
            raise SystemExit("regenerate docs/index.html with scripts/build_site.py")
    else:
        dest.write_bytes(content)
