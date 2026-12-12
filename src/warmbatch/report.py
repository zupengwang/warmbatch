"""Numeric-only data for the self-contained, offline replay."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

from .core import Plan


def summary(p: Plan, *, byte_mode: bool = False) -> dict[str, Any]:
    before = p.before.cached(p.cache_tokens)
    after = p.after.cached(p.cache_tokens)
    return {
        "mode": "serial LRU estimate",
        "unit": "bytes" if byte_mode else "tokens",
        "requests": len(p.order),
        "block_size": p.before.block_size,
        "capacity": p.cache_tokens,
        "window": p.window,
        "total": p.before.total,
        "prefill_before": p.before.total - before,
        "prefill_after": p.before.total - after,
        "saved": after - before,
        "original_capacity_for_same_hits": p.before.capacity_for(after),
        "order": p.order,
    }


def payload(p: Plan, *, byte_mode: bool = False) -> dict[str, Any]:
    return {
        **summary(p, byte_mode=byte_mode),
        "lengths": p.before.lengths,
        "before": p.before.runs,
        "order": p.candidate.order,
        "after": p.candidate.runs,
    }


def render(p: Plan, *, byte_mode: bool = False) -> str:
    """Include only shape and reuse statistics, with no input names, text, IDs or paths."""
    return _page(payload(p, byte_mode=byte_mode))


def _page(data: dict[str, Any]) -> str:
    def asset(name: str) -> str:
        return files("warmbatch").joinpath(name).read_text(encoding="utf-8")

    obj = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return (
        asset("report.html")
        .replace("/*STYLE*/", asset("style.css"))
        .replace("/*ENGINE*/", asset("engine.js"))
        .replace("/*CARD*/", asset("card.js"))
        .replace("/*APP*/", asset("app.js"))
        .replace("/*DATA*/null", obj.replace("<", r"\u003c"))
    )
