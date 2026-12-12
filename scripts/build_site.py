"""Generate a standalone GitHub Pages demo from recorded numeric data only."""

import argparse
import json
import statistics
from pathlib import Path

from warmbatch.report import _page

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


def dataset(trace, case):
    replay = json.loads((RESULTS / trace).read_text())
    record = json.loads((RESULTS / case).read_text())
    assert replay["order"] == record["orders"]["warmbatch"]
    assert replay["lengths"] == record["lengths"]
    assert replay["total"] == record["input_tokens"]
    assert replay["capacity"] == record["prediction"]["capacity"]
    replay["benchmark"] = {
        name: statistics.median(t["elapsed_s"] for t in record["trials"] if t["name"] == name)
        for name in ("input", "warmbatch", "sort")
    }
    return replay


def site():
    replay = dataset("replay.json", "squad.json")
    replay["large"] = dataset("replay7b.json", "auto7b.json")
    social = """<meta property="og:type" content="website">
<meta property="og:title" content="WarmBatch · Same prompts. Less prefill.">
<meta property="og:description" content="Replay shared LLM prefixes, find the cache budget that matters, and reorder a batch locally.">
<meta property="og:url" content="https://zupengwang.github.io/warmbatch/">
<meta property="og:image" content="https://zupengwang.github.io/warmbatch/social.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">"""
    return _page(replay).replace("<!--SOCIAL-->", social)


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
