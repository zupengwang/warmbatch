/* Same block model as core.py. No imports, storage, network, or dynamic code. */
const WarmBatch = (() => {
  'use strict';
  function hits(trace, capacity, block) {
    const limit = Math.floor(capacity / block);
    return trace.map(row => {
      let n = 0;
      for (const [rank, size] of row) n += Math.min(size, Math.max(0, limit - rank + 1));
      return n * block;
    });
  }
  const sum = values => values.reduce((a, b) => a + b, 0);
  function saturation(trace, block, floor) {
    let n = floor;
    for (const row of trace) {
      for (const [rank, size] of row) n = Math.max(n, (rank + size - 1) * block);
    }
    return n;
  }
  function minimum(d) {
    return Math.ceil(d.lengths.reduce((a, b) => Math.max(a, b), 0) / d.block_size) * d.block_size;
  }
  function capacityFor(d, target) {
    const block = d.block_size;
    let lo = minimum(d) / block;
    let hi = saturation(d.before, block, lo * block) / block;
    const enough = k => sum(hits(d.before, k * block, block)) >= target;
    if (!enough(hi)) return null;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (enough(mid)) hi = mid;
      else lo = mid + 1;
    }
    return lo * block;
  }
  function replay(d, capacity) {
    const a = hits(d.before, capacity, d.block_size);
    const b = hits(d.after, capacity, d.block_size);
    const input = d.total - sum(a);
    const proposed = d.total - sum(b);
    const keep = proposed >= input;
    return {a, b: keep ? a : b, input, planned: keep ? input : proposed, keep,
            order: keep ? d.lengths.map((_, i) => i) : d.order};
  }
  // Counts use input indices for both orders. The final block is ineligible,
  // even for an exactly aligned prompt. Only prior full-prefix hits can be lost.
  function explain(d, result) {
    const b = d.block_size;
    function classify(trace, order, cached) {
      const rows = [];
      for (let i = 0; i < trace.length; i++) {
        const index = order ? order[i] : i;
        const length = d.lengths[index];
        const eligible = Math.floor((length - 1) / b) * b;
        const seen = b * trace[i].reduce((n, run) => n + run[1], 0);
        rows[index] = {cached: cached[i], evicted: seen - cached[i],
                       unseen: eligible - seen, tail: length - eligible};
      }
      return rows;
    }
    const before = classify(d.before, null, result.a);
    return {before, after: result.keep ? before : classify(d.after, result.order, result.b)};
  }

  function trace(paths, lengths, order, b, count) {
    const stack = new Int32Array(paths.length + 1);
    const last = new Int32Array(count);
    let total = 0;
    function add(t, delta) {
      total += delta;
      while (t < stack.length) {
        stack[t] += delta;
        t += t & -t;
      }
    }
    function newer(t) {
      let n = total;
      while (t > 0) {
        n -= stack[t];
        t -= t & -t;
      }
      return n;
    }
    return order.map((index, slot) => {
      const path = paths[index], t = slot + 1;
      const eligible = Math.floor((lengths[index] - 1) / b);
      const runs = [], moves = [];
      for (let i = 0; i < path.length && last[path[i]];) {
        const time = last[path[i]];
        let j = i + 1;
        while (j < path.length && last[path[j]] === time) j++;
        if (i < eligible) runs.push([newer(time) + 1, Math.min(j, eligible) - i]);
        moves.push([time, i - j]);
        i = j;
      }
      for (const [time, delta] of moves) add(time, delta);
      add(t, Math.ceil(lengths[index] / b));
      for (const node of path) last[node] = t;
      return runs;
    });
  }

  // Intern exact edges. A prefix is never shared between different domains.
  function build(rows, keys, b, windowSize, unit) {
    if (!rows.length || !Number.isInteger(b) || b < 1 ||
        !Number.isInteger(windowSize) || windowSize < 1) throw Error('invalid');
    const roots = new Map(), edges = new Map(), counts = [0];
    const paths = rows.map((row, i) => {
      if (!roots.has(keys[i])) roots.set(keys[i], -(roots.size + 1));
      let parent = roots.get(keys[i]);
      const path = [];
      for (let j = 0; j + b <= row.length; j += b) {
        const key = parent + '/' + row.slice(j, j + b).join(',');
        if (!edges.has(key)) {
          edges.set(key, counts.length);
          counts.push(0);
        }
        parent = edges.get(key);
        counts[parent]++;
        path.push(parent);
      }
      return path;
    });
    const lengths = rows.map(row => row.length);
    const original = rows.map((_, i) => i);
    const order = [];
    const shared = paths.map(path => {
      const end = path.findIndex(node => counts[node] === 1);
      return end === -1 ? path : path.slice(0, end);
    });
    function compare(a, b) {
      const x = shared[a], y = shared[b];
      for (let i = 0; i < Math.min(x.length, y.length); i++) {
        if (x[i] !== y[i]) return x[i] - y[i];
      }
      return x.length - y.length;
    }
    for (let i = 0; i < rows.length; i += windowSize) {
      const chunk = original.slice(i, i + windowSize).sort(compare);
      for (const id of chunk) order.push(id);
    }
    const before = trace(paths, lengths, original, b, counts.length);
    const after = trace(paths, lengths, order, b, counts.length);
    const d = {before, after, order, lengths, unit, block_size: b, requests: rows.length,
               total: sum(lengths), window: windowSize};
    d.capacity = minimum(d);
    return d;
  }

  // JSON.parse validates syntax but silently discards earlier duplicate keys.
  // Inspect only object boundaries and quoted names in the validated source.
  function uniqueKeys(line) {
    const objects = [];
    for (let i = 0; i < line.length; i++) {
      if (line[i] === '{') objects.push(new Set());
      else if (line[i] === '}') objects.pop();
      else if (line[i] === '"') {
        const start = i;
        while (++i < line.length && line[i] !== '"') {
          if (line[i] === '\\') i++;
        }
        let j = i + 1;
        while (j < line.length && /\s/.test(line[j])) j++;
        if (line[j] !== ':') continue;
        const key = JSON.parse(line.slice(start, i + 1));
        const current = objects[objects.length - 1];
        if (current.has(key)) throw Error('invalid');
        current.add(key);
      }
    }
  }
  function parseFile(text, block, windowSize) {
    const lines = text.replace(/\r?\n$/, '').split(/\r?\n/);
    if (!text || lines.length > 20000) throw Error('size');
    const names = ['model', 'cache_salt', 'adapter', 'lora', 'lora_request', 'tenant', 'tenant_id'];
    const rows = [], keys = [], encoder = new TextEncoder();
    let unit, size = 0;
    for (const line of lines) {
      let r;
      try { r = JSON.parse(line); uniqueKeys(line); } catch { throw Error('invalid'); }
      if (!r || typeof r !== 'object' || Array.isArray(r)) throw Error('invalid');
      const body = Object.hasOwn(r, 'body') ? r.body : r;
      if (!body || typeof body !== 'object' || Array.isArray(body) ||
          ['messages','multi_modal_data','prompt_embeds','images'].some(k => Object.hasOwn(body,k)))
        throw Error('format');
      const ids = body.prompt_token_ids;
      const textMode = typeof body.prompt === 'string';
      if (Object.hasOwn(body, 'prompt') === Object.hasOwn(body, 'prompt_token_ids')) throw Error('format');
      if (textMode ? !body.prompt.length : !Array.isArray(ids) || !ids.length ||
          !ids.every(n => Number.isSafeInteger(n) && n >= 0)) throw Error('format');
      const current = textMode ? 'bytes' : 'tokens';
      if (unit && current !== unit) throw Error('format');
      unit = current;
      const row = textMode ? encoder.encode(body.prompt) : ids;
      size += row.length;
      if (size > 2000000 || size / block > 400000) throw Error('size');
      rows.push(row);
      const domain = [r, body].flatMap(s => names.map(k => s[k] ?? null));
      if (domain.some(k => k !== null && typeof k !== 'string' && !Number.isSafeInteger(k)))
        throw Error('domain');
      keys.push(JSON.stringify(domain));
    }
    return {data: build(rows, keys, block, windowSize || rows.length, unit), lines};
  }
  return {build, hits, replay, explain, saturation, capacityFor, minimum, parseFile};
})();
if (typeof module !== 'undefined') module.exports = WarmBatch;
