# Contributing to WarmBatch

A useful first contribution is a counterexample. Share a small synthetic batch where the model misses an eviction, the estimated benefit goes away under concurrency, or a different ordering wins. [Open a benchmark report](https://github.com/zupengwang/warmbatch/issues/new?template=benchmark.yml) with aggregate results. Keep private prompts, token IDs from production, raw reports, hostnames, identifiers and credentials out of issues.

## Local checks

Run the following from a checkout, with Python 3.10+ and Node.js 22+ for browser parity. Tests use the standard library.

```sh
python -m pip install .
python -m unittest discover -s tests -v
python scripts/check_results.py
python scripts/build_site.py --check
python scripts/build_preview.py --check
python scripts/build_zipapp.py
python -I dist/warmbatch.pyz demo
```

For active development on a Unix shell, use `export PYTHONPATH=src` to test edits without reinstalling. The browser code lives in `src/warmbatch`. Run `python scripts/build_site.py` to regenerate the self-contained Pages file. The preview is generated from actual GPU counters with `python scripts/build_preview.py`.

## Design checks

- Preserve one-to-one request identity even when responses arrive out of order. Include a regression test for duplicate IDs or reordered records when changing I/O.
- Compare any new rank or partition optimization against a simple reference. Keep assumptions about cache keys and block release order explicit.
- Exercise both English and Chinese layouts for interface changes. The replay works offline with no remote fonts, analytics or JavaScript imports.
- For performance claims, include the input order, token-sort baseline, model, engine, KV capacity, output length, concurrency, repetitions, output drift and observed cache hits. State what timing includes.

A GPU is optional for contributing. The [benchmark recipe](benchmarks/README.md) is separate from CI.
