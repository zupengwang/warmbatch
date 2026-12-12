"""Differential tests between the zero-dependency JS and Python planners."""

import json
import random
import shutil
import subprocess
import unittest
from dataclasses import asdict
from pathlib import Path

from warmbatch import plan
from warmbatch.report import payload

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
const w = require('./src/warmbatch/engine.js');
const results = JSON.parse(require('fs').readFileSync(0,'utf8')).map(t => {
  const d = w.build(t.rows, t.keys, t.block, t.window, 'tokens');
  const r = w.replay(d,t.capacity);
  return [d.before, d.after, d.order, r.order, r.input, r.planned,
          w.capacityFor(d, d.total - r.planned), w.explain(d, r)];
});
process.stdout.write(JSON.stringify(results));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is only needed for browser parity tests")
class TestBrowser(unittest.TestCase):
    def test_parity(self):
        rng = random.Random(1234)
        cases, answers = [], []
        for _ in range(300):
            size = rng.randint(1, 38)
            rows = []
            for _ in range(size):
                prefix = rng.choice(rows)[: rng.randint(1, 40)] if rows else []
                rows.append(prefix + rng.choices(range(5), k=rng.randint(int(not prefix), 20)))
            block = rng.choice([1, 2, 4, 8, 16])
            window = rng.randint(1, size)
            keys = rng.choices(["a", "a", "a", "b"], k=size)
            capacity = (max(map(len, rows)) + block - 1) // block * block + rng.randint(0, 50)
            opts = dict(rows=rows, keys=keys, block=block, window=window, capacity=capacity)
            cases.append(opts)
            p = plan(rows, cache_tokens=capacity, block_size=block, keys=keys, window=window)
            report = payload(p)
            answers.append(
                [
                    report["before"],
                    report["after"],
                    report["order"],
                    p.order,
                    report["prefill_before"],
                    report["prefill_after"],
                    report["original_capacity_for_same_hits"],
                    {
                        "before": [asdict(item) for item in p.before.explain(capacity)],
                        "after": [asdict(item) for item in p.restore(p.after.explain(capacity))],
                    },
                ]
            )
        proc = subprocess.run(
            ["node", "-e", SCRIPT],
            cwd=ROOT,
            input=json.dumps(cases),
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        actual = json.loads(proc.stdout)
        for i, (a, b) in enumerate(zip(actual, answers, strict=True)):
            self.assertEqual(a, json.loads(json.dumps(b)), f"workload {i}")

    def test_input_modes(self):
        script = r"""
const w = require('./src/warmbatch/engine.js');
const assert = require('node:assert/strict');
const str = rows => rows.map(r=>JSON.stringify(r)).join('\r\n')+'\r\n';
const a = w.parseFile(str([{prompt:'你好'},{prompt:'café'}]),2,0);
assert.equal(a.data.unit,'bytes');
assert.deepEqual(a.data.lengths,[6,5]);
const b = w.parseFile(str(['x','y'].map(k=>({body:{prompt_token_ids:[1,2,3],tenant:k}}))),2,0);
assert.deepEqual(b.data.before,[[],[]]);
assert.throws(()=>w.parseFile('{"prompt":"x","prompt":"y"}',2,0));
assert.throws(()=>w.parseFile('{"body":{"prompt":"x","prom\\u0070t":"y"}}',2,0));
assert.equal(w.parseFile(str([{prompt:'"}{" : \\"test',extra:[{a:1},{a:1}]}]),2,0).data.requests,1);
for(const bad of [[{}],[{prompt_token_ids:[true]}],[{messages:[]}],[{prompt:'a'},{prompt_token_ids:[1]}],
                   [{prompt_token_ids:[9007199254740992]}],[{prompt:'a',body:[]}],[{prompt:'x',images:[]}]])
  assert.throws(()=>w.parseFile(str(bad),2,0));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True, timeout=10)
