"""Build a standalone README visualization from measured per-request cache hits."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
ORANGE = "#ff8152"
GREEN = "#acf1c5"


def render():
    data = json.loads((ROOT / "benchmarks/results/squad.json").read_text())
    trials = {r["name"]: r for r in data["trials"] if r["repeat"] == 0}
    median = {k: v["elapsed_s"] for k, v in data["medians"].items()}
    ratio = median["input"] / median["warmbatch"]
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-labelledby="t d">
<title id="t">WarmBatch · A shuffled batch and a prefix-aware batch</title>
<desc id="d">Measured on a single RTX 3090 with 256 MiB of KV cache. Most requests on the right reuse over half their prefix. Token sorting achieves similar speed.</desc>
<style>
text{font-family:"Helvetica Neue",Arial,sans-serif;fill:#f7fbf8}
.mono{font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
.muted{fill:#bdd3ca}.mint{fill:#acf1c5}.orange{fill:#ff8152}
@keyframes scan{0%,8%{opacity:.25}40%,100%{opacity:1}}
@media(prefers-reduced-motion:no-preference){.col{animation:scan 4s ease-out 1 backwards}}
</style>
<rect width="1200" height="630" rx="28" fill="#152b27"/>
<path transform="translate(58 40) scale(1.15)" fill="#ff8152" d="M0 5h6l5.5 16L15 11l-2-6h6l5.5 16L30 5h6l-8.2 23h-6.5L18 19l-3.2 9H8.2z"/>
<path d="M58 106H1142 M58 514H1142" stroke="#45615a"/>
"""
    ]

    def label(x, y, size, text, style=""):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" {style}>{escape(text)}</text>')

    label(112, 73, 32, "WarmBatch", 'font-weight="700" letter-spacing="-1.2"')
    label(1142, 70, 18, "RTX 3090    /    vLLM 0.28.0", 'text-anchor="end" class="mono muted"')
    label(56, 184, 64, "Same prompts.", 'font-weight="650" letter-spacing="-3.4"')
    label(
        56,
        251,
        68,
        "Less prefill.",
        'class="orange" style="font-family:Georgia,serif;font-style:italic" letter-spacing="-3"',
    )
    label(
        1140,
        209,
        100,
        f"{ratio:.2f}\N{MULTIPLICATION SIGN}",
        'text-anchor="end" class="mint" font-weight="650" letter-spacing="-6"',
    )
    label(1140, 248, 23, "speedup over shuffled input", 'text-anchor="end" class="muted"')
    for x, key, name in ((58, "input", "Shuffled"), (628, "warmbatch", "WarmBatch")):
        label(x, 316, 25, name, 'font-weight="600"')
        label(x + 512, 316, 25, f"{median[key]:.2f} s", 'text-anchor="end" class="mono"')
        order = data["orders"][key]
        for col in range(24):
            parts.append(f'<g class="col" style="animation-delay:{col * 0.035:.3f}s">')
            for row in range(6):
                i = order[24 * row + col]
                ratio_hit = trials[key]["hits_by_input"][i] / data["lengths"][i]
                color = GREEN if ratio_hit >= 0.5 else ORANGE
                parts.append(
                    f'<rect x="{x + col * 21.5:g}" y="{338 + row * 20}" width="17.5" height="16" rx="3" fill="{color}"/>'
                )
            parts.append("</g>")
    for x, color, label_text in ((58, ORANGE, "Mostly computed"), (279, GREEN, "Mostly cached")):
        parts.append(f'<rect x="{x}" y="477" width="13" height="13" rx="2" fill="{color}"/>')
        label(x + 22, 489, 18, label_text, 'class="muted"')
    label(1140, 489, 18, "One tile per request  ·  first run", 'text-anchor="end" class="muted"')
    label(
        58,
        555,
        22,
        "144 SQuAD requests   /   Qwen2.5-1.5B   /   256 MiB KV cache",
        'font-weight="550"',
    )
    label(
        58,
        592,
        19,
        f"Median of 6 cold-cache runs per order. Full token sort took {median['sort']:.2f} s. Results vary by workload.",
        'class="muted"',
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "docs/preview.svg"
    content = render().encode()
    if args.check:
        if path.read_bytes() != content:
            raise SystemExit("regenerate docs/preview.svg with scripts/build_preview.py")
    else:
        path.write_bytes(content)
