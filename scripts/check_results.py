"""Check the public measurements without a GPU, then print their median timings."""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

from warmbatch import Trace

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
NAMES = ("input", "sort", "warmbatch")


def check(path):
    data = json.loads(path.read_text())
    assert data["schema"] == 1
    lengths = data["lengths"]
    n = len(lengths)
    assert n == data["case"]["questions"] * data["case"]["documents"]
    assert sum(lengths) == data["input_tokens"]
    assert data["prediction"]["capacity"] >= max(lengths)
    assert re.fullmatch("[0-9a-f]{64}", data["input_sha256"])
    assert set(data["orders"]) == set(NAMES)
    assert data["orders"]["input"] == list(range(n))
    assert len(data["trials"]) == 3 * data["case"]["runs"]
    assert data["trials"][0]["name"] == "input"
    digest = data["trials"][0]["output_sha256"]
    for name in NAMES:
        assert sorted(data["orders"][name]) == list(range(n))
        trials = [r for r in data["trials"] if r["name"] == name]
        assert [r["repeat"] for r in trials] == list(range(data["case"]["runs"]))
        for r in trials:
            assert r["elapsed_s"] > 0 and r["generate_s"] > 0
            assert min(r["restore_s"], r["plan_s"]) >= 0
            assert math.isclose(
                r["elapsed_s"], r["generate_s"] + r["plan_s"] + r["restore_s"], abs_tol=2.1e-6
            )
            assert len(r["hits_by_input"]) == n
            assert sum(r["hits_by_input"]) == r["cached"]
            assert all(
                0 <= h < length for h, length in zip(r["hits_by_input"], lengths, strict=True)
            )
            if data["case"]["disable_apc"]:
                assert r["cached"] == 0
            assert 0 <= r["match_first_input_run"] <= n
            assert (r["match_first_input_run"] == n) == (r["output_sha256"] == digest)
            assert n <= r["output_tokens"] <= n * data["case"]["decode"]
        for k, value in data["medians"][name].items():
            assert statistics.median(r[k] for r in trials) == value
    if path.stem in ("squad", "auto7b"):
        replay_name = "replay.json" if path.stem == "squad" else "replay7b.json"
        replay = json.loads((RESULTS / replay_name).read_text())
        assert replay["order"] == data["orders"]["warmbatch"]
        for key, name in (("before", "input"), ("after", "warmbatch")):
            order = data["orders"][name]
            trace = Trace(
                tuple(order),
                tuple(lengths[i] for i in order),
                tuple(tuple(tuple(pair) for pair in row) for row in replay[key]),
                replay["block_size"],
                (),
            )
            assert trace.cached(replay["capacity"]) == data["prediction"]["cached_" + key]
            assert trace.saturation == data["prediction"]["saturation_" + key]
            assert trace.total - trace.cached(replay["capacity"]) == replay["prefill_" + key]
    med = data["medians"]
    a, b, c = (med[name]["elapsed_s"] for name in NAMES)
    print(
        f"{path.stem:12s} {n:4} rows    input {a:7.3f}s    sort {b:7.3f}s    warmbatch {c:7.3f}s    input/warmbatch {a / c:.3f}x"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run with Python assertions enabled")
    for report in sorted(RESULTS.glob("*.json")):
        if not report.stem.startswith("replay"):
            check(report)
