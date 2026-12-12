(() => {
  'use strict';
  const W = WarmBatch, $ = id => document.getElementById(id);
  const zh = {
    how: '工作原理', tool: '离线大模型批处理', head: '提示词不变。', accent: '少做重复计算。',
    lede: '调整独立请求的执行顺序，让共享前缀在缓存被淘汰前再次用上。所有提示词保持原样。',
    open: '打开 JSONL', start: '在 Python 中使用', real: 'RTX 3090 实测', vs: '相对打乱顺序的加速比',
    trial: '每种顺序清空前缀缓存后测 6 轮，取中位数。144 条 SQuAD 请求，256 MiB KV 缓存，Qwen2.5-1.5B，vLLM 0.28.0。',
    limits: '适用条件', savedLabel: '预计减少的预填充量', estimate: '串行 LRU 模拟', replay: '缓存回放',
    reset: '重置', incoming: '输入顺序', compute: '需计算', reuse: '可复用', play: '▶ 回放',
    misses: '为什么没命中缓存？', saveCard: '保存对比图 PNG', cardHint: '只含汇总数字，分享前请检查。',
    breaknote: '顺序不变时，扩大缓存只能找回因容量不足被淘汰的块。首次出现或前缀不匹配都计入未见过的块。末块需计算。以上归因来自串行模拟，不读取引擎内部状态。',
    budget: 'KV 缓存容量', default: '恢复初始容量', ordered: '保存重排后的 JSONL', map: '保存恢复索引',
    sizing: '缓存容量分析', curveTitle: '多大的缓存能消除顺序差异？', bench: '实测说明',
    evidenceTitle: '如何读这组 GPU 数据', benchP: '24 篇文档，每篇对应 6 个问题。将 144 条独立请求打乱后执行，简单的 token 字典序排序在这里也有效。计时包括规划、推理和结果归位，不计分词和加载模型。',
    drift: '输入 token 序列逐条一致。即使使用贪心解码，相对首轮原序结果，重排后每轮仍有 3–4 条答案不同，重复原序也有 0–2 条不同。上线前请复核输出。',
    raw: '查看方法、对照组和原始数据 ↗', use: '在本地运行',
    install: '核心功能只需 Python 标准库。先运行示例，再换成自己的 token ID 文件或本地分词器目录。',
    copy: '复制', python: 'Python 接入示例', guide: '适用条件',
    q1: '哪些请求适合重排？', a1: '有长公共前缀、两次使用之间容易被淘汰的独立请求最适合。不要重排有依赖的对话轮次、流式请求或带状态的工具调用。不同模型、适配器和租户需分别隔离。',
    q2: '复用是怎么算的？', a2: '按完整的共享前缀块分组，计算每块再次命中需要的容量。从空缓存开始，串行处理，每次至少留一个 token 计算 logits。模拟不含解码、并发时固定的块和特定引擎策略。收益为零时保留原顺序。',
    q3: '我的数据会离开浏览器吗？', a3: '文件只在当前标签页内处理，无分析请求、跟踪器或本地持久存储。主动保存的文件可能含有私有文本，索引记录行号。报告仍可能暴露长度、顺序和前缀共享关系。',
    q4: '怎么恢复原顺序？', a4: '同时保存重排文件和索引。按新顺序执行，每个位置按执行顺序返回一条 JSON 结果，再运行下方命令。若接口乱序返回，请改用 CLI 并在规划时指定 --id-field。',
    feedback: '提交反馈 ↗', formats: '每行一个 JSON 对象，使用 prompt_token_ids，或用 prompt 字符串按 UTF-8 字节粗估。支持嵌套 body。对话模板和自定义隔离键请用 CLI。',
    block: '块大小', window: '重排窗口', all: '整批', file: '选择或拖入文件',
    size: '仅在本地处理 · 至多 10 MiB / 20,000 条', example: '试用示例 JSONL →'
  };
  const elements = Array.from(document.querySelectorAll('[data-t]'));
  const en = Object.fromEntries(elements.map(el => [el.dataset.t, el.textContent]));
  const isSite = !!DATA.benchmark;
  let chinese = location.hash === '#zh' || (!location.hash && navigator.language.startsWith('zh'));
  let large = isSite && ['#7b','#zh-7b'].includes(location.hash);
  if (location.hash === '#zh-7b') chinese = true;
  const selected = () => large ? DATA.large : DATA;
  let d = selected(), imported = null, sample = false, result, cap, inverse = [], bucket = 1;
  let timer = 0, errorCode = '', curveCache = null;
  const tr = (a,b) => chinese ? b : a;
  const fmt = n => n.toLocaleString('en-US');
  const percent = (a,b) => (100 * (a - b) / a).toFixed(1) + '%';
  const unit = () => d.unit === 'bytes' ? tr('bytes','字节') : 'tokens';
  const source = () => imported ? (sample ? tr('Example','示例') : tr('Local JSONL','本地 JSONL')) :
    (isSite ? (large ? '7B · SQuAD' : '1.5B · SQuAD') : tr('Local report','本地报告'));
  function label(id, text) { $(id).textContent = text; }
  function language() {
    document.documentElement.lang = chinese ? 'zh-CN' : 'en';
    label('lang', tr('中文','EN'));
    for (const el of elements) el.textContent = (chinese ? zh : en)[el.dataset.t];
    $('close').setAttribute('aria-label', tr('Close','关闭'));
    $('curve').setAttribute('aria-label', tr('Uncached input by cache capacity','不同缓存容量下需要计算的输入量'));
    if (isSite) {
      $('evidence').hidden = $('protocol').hidden = false;
      const data = selected().benchmark;
      $('smallModel').setAttribute('aria-pressed', String(!large));
      $('largeModel').setAttribute('aria-pressed', String(large));
      if (large) {
        document.querySelector('[data-t="trial"]').textContent = tr(
          'Median of 3 cold-cache runs per order · 176 SQuAD requests · auto-sized KV · Qwen2.5-7B · vLLM 0.28.0.',
          '每种顺序清空前缀缓存后测 3 轮，取中位数。176 条 SQuAD 请求，自动分配 KV 缓存，Qwen2.5-7B，vLLM 0.28.0。');
        document.querySelector('[data-t="benchP"]').textContent = tr(
          'Four questions per article, 44 articles, 176 shuffled requests. vLLM sized the cache automatically at 90% GPU memory utilization. Time includes planning, inference and restoring order. Tokenization, loading and compilation are excluded.',
          '44 篇文档，每篇对应 4 个问题，共 176 条打乱顺序的请求。vLLM 按 90% 显存利用率配置自动分配缓存。计时包含规划、推理和恢复顺序，不含分词、加载、编译。');
        document.querySelector('[data-t="drift"]').textContent = tr(
          'All inputs matched. Per planned run, 1–2 of 176 greedy outputs differed from the first shuffled run. Input-order repeats differed on 0–1. Full token sorting was slightly faster on this workload.',
          '所有输入逐条一致。相对首轮原序结果，贪心解码下每轮重排有 1–2 条生成结果不同，原序复跑有 0–1 条不同。普通 token 字典序排序在这个负载下略快。');
      }
      label('ratio', (data.input / data.warmbatch).toFixed(2) + '×');
      $('times').replaceChildren();
      for (const [name, key] of [[tr('Shuffled','打乱顺序'),'input'], ['WarmBatch','warmbatch'], [tr('Token sort','字典序排序'),'sort']]) {
        const row = document.createElement('div');
        row.className = 'timing';
        const track = document.createElement('div'), bar = document.createElement('i');
        track.className = 'track';
        bar.style.width = (100 * data[key] / Math.max(...Object.values(data))) + '%';
        track.append(bar);
        const time = document.createElement('strong');
        time.textContent = data[key].toFixed(2) + 's';
        row.append(name, track, time);
        $('times').append(row);
      }
    } else {
      $('local-summary').hidden = false;
      label('local-result', percent(DATA.prefill_before, DATA.prefill_after));
      label('local-caption', fmt(DATA.requests) + tr(' requests at a budget of ', ' 条请求，初始容量 ') +
        fmt(DATA.capacity) + ' ' + (DATA.unit === 'bytes' ? tr('UTF-8 bytes (proxy)', 'UTF-8 字节（粗估）') : 'tokens') + tr('. Serial LRU model.','。串行 LRU 模拟。'));
    }
    if (errorCode) showError(errorCode);
  }
  function stop() {
    cancelAnimationFrame(timer);
    timer = 0;
    label('play', tr(en.play, zh.play));
    for (const el of document.querySelectorAll('.dim,.link')) el.classList.remove('dim','link');
  }
  function play() {
    if (timer) { stop(); return; }
    const tiles = [$('left').children, $('right').children];
    const start = performance.now();
    label('play', tr('■ Stop', '■ 停止'));
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) { stop(); label('play', tr('Motion off','已关闭动画')); return; }
    let previous = -1;
    function frame(now) {
      const progress = (now - start) / 3800;
      if (progress >= 1) { stop(); return; }
      const current = Math.floor(progress * tiles[0].length);
      if (current !== previous) {
        for (const list of tiles) {
          for (let j = 0; j < list.length; j++) {
            list[j].classList.toggle('dim', j > current);
            list[j].classList.toggle('link', j === current);
          }
        }
        previous = current;
      }
      timer = requestAnimationFrame(frame);
    }
    timer = requestAnimationFrame(frame);
  }
  function grid(side, order, hits, uncached) {
    const board = $(side);
    label(side + '-count', fmt(uncached) + ' ' + unit() + tr(' to compute',' 需计算'));
    board.setAttribute('aria-label', tr('Uncached input: ','需计算的输入量 ') + fmt(uncached) + ' ' + unit());
    const cells = Math.ceil(order.length / bucket);
    const columns = cells <= 24 ? cells : Math.ceil(cells / Math.ceil(cells / 24));
    board.style.gridTemplateColumns = 'repeat(' + columns + ',minmax(0,1fr))';
    const fragment = document.createDocumentFragment();
    for (let i = 0; i < order.length; i += bucket) {
      const el = document.createElement('span');
      el.className = 'tile';
      let n = 0, count = 0;
      for (let j = i; j < Math.min(i + bucket, order.length); j++) {
        n += d.lengths[order[j]];
        count += hits[j];
      }
      const pct = (100 * count / n).toFixed(2) + '%';
      el.style.background = 'linear-gradient(0deg,var(--mint) ' + pct + ',var(--flame) ' + pct + ')';
      el.title = (bucket === 1 ? tr('Input row ','输入行 ') + (order[i]+1) : tr('Slots ','执行位置 ') + (i+1) + '–' + Math.min(order.length,i+bucket)) +
        ' · ' + fmt(count) + '/' + fmt(n) + tr(' reused',' 已复用');
      if (bucket === 1) {
        const other = side === 'left' ? 'right' : 'left';
        const match = side === 'left' ? inverse[i] : order[i];
        const link = on => {
          if (timer) return;
          el.classList.toggle('link', on);
          $(other).children[match]?.classList.toggle('link', on);
        };
        el.onmouseenter = () => link(true);
        el.onmouseleave = () => link(false);
      }
      fragment.append(el);
    }
    board.replaceChildren(fragment);
  }
  function svg(tag, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    $('curve').append(el);
  }
  function plot() {
    const lo = +$('capacity').min, hi = +$('capacity').max, b = d.block_size;
    const x = a => 60 + 440 * (a - lo) / Math.max(hi-lo,1);
    const y = n => 162 - 125 * n / d.total;
    if (!curveCache) {
      const points = new Set([lo, hi, d.capacity]);
      const steps = Math.min(100, Math.max(1, (hi-lo) / b));
      for (let i = 0; i <= steps; i++) points.add(lo + b * Math.round(i * (hi-lo) / steps / b));
      curveCache = Array.from(points).sort((a,b) => a-b).map(k => {
        const a = d.total - W.hits(d.before,k,b).reduce((x,y) => x+y,0);
        const z = d.total - W.hits(d.after,k,b).reduce((x,y) => x+y,0);
        return [k, a, Math.min(a,z)];
      });
    }
    $('curve').replaceChildren();
    const grey = '#566661', orange = '#d44a20', green = '#26765c';
    svg('text',{x:60, y:16, fill:grey},tr('Uncached input','需计算的输入比例'));
    for (const f of [0, .5, 1]) {
      const h = y(f * d.total);
      svg('path',{d:'M60 '+h+'H500',stroke:'#ced7ce'});
      svg('text',{x:48,y:h+4,'text-anchor':'end',fill:grey},(100*f)+'%');
    }
    for (const [n,color] of [[1,orange],[2,green]]) {
      const path = curveCache.map(([k,...v],i) => (i?'L':'M') + x(k) + ' ' + y(v[n-1])).join('');
      svg('path',{d:path,stroke:color,fill:'none','stroke-width':3,'stroke-linejoin':'round'});
    }
    svg('path',{d:'M'+x(cap)+' 30V163',stroke:grey,'stroke-dasharray':'3 3'});
    for (const [n,color] of [[result.input,orange],[result.planned,green]])
      svg('circle',{cx:x(cap),cy:y(n),r:5,fill:color,stroke:'#fff','stroke-width':1.6});
    svg('text',{x:60,y:187,fill:grey},fmt(lo));
    svg('text',{x:280,y:187,'text-anchor':'middle',fill:grey},tr('KV budget','缓存容量')+' / '+unit());
    svg('text',{x:500,y:187,'text-anchor':'end',fill:grey},fmt(hi));
  }
  function breakdown() {
    if (!$('breakdown').open) return;
    const rows = W.explain(d, result);
    label('countUnit',unit());
    $('attribution').replaceChildren();
    let lost = 0, unseen = 0;
    for (const [key, name] of [
      ['cached',tr('Cached','命中')],
      ['evicted',tr('Lost to capacity','容量淘汰')],
      ['unseen',tr('No earlier prefix','首次出现')],
      ['tail',tr('Final block','末块')]
    ]) {
      const row = document.createElement('tr');
      const heading = document.createElement('th');
      heading.scope = 'row'; heading.textContent = name;
      row.append(heading);
      for (const side of ['before','after']) {
        const value = rows[side].reduce((n,item) => n + item[key],0);
        if (side === 'before' && key === 'evicted') lost = value;
        if (side === 'before' && key === 'unseen') unseen = value;
        const cell = document.createElement('td');
        cell.textContent = fmt(value); row.append(cell);
      }
      $('attribution').append(row);
    }
    label('diagnosis', lost > 0 ?
      tr('At most ','保持输入顺序，扩大缓存最多可再复用 ') + fmt(lost) + ' ' + unit() +
        tr(' could be recovered by adding capacity in input order.','。') :
      unseen > 0 ? tr('More capacity would not help the input order. Check shared prefixes, templates and cache domains.',
        '扩大缓存不会改善原序命中量。可检查公共前缀、模板和缓存隔离键。') :
      tr('All reusable blocks already fit.','所有能复用的块都已命中。'));
  }
  $('breakdown').ontoggle = breakdown;
  function refresh() {
    stop();
    cap = +$('capacity').value;
    result = W.replay(d, cap);
    const raw = d.lengths.map((_, i) => i);
    inverse = Array(d.requests);
    result.order.forEach((original, slot) => { inverse[original] = slot; });
    bucket = Math.ceil(d.requests / 192);
    const u = unit(), proxy = d.unit === 'bytes';
    label('source', source() + ' · ' + fmt(d.requests) + tr(' requests', ' 条请求') +
        (proxy ? tr(' · byte proxy',' · 字节粗估') : ''));
    label('granularity', bucket === 1 ? tr('One cell per request','每格一条请求') :
      tr('Up to ','每格至多 ') + bucket + tr(' requests per cell',' 条请求'));
    grid('left', raw, result.a, result.input);
    grid('right', result.order, result.b, result.planned);
    label('budget', fmt(cap) + ' ' + u);
    document.querySelector('[data-t="budget"]').textContent = proxy ?
      tr('Input byte budget', '输入字节预算') : tr(en.budget, zh.budget);
    const lo = +$('capacity').min, hi = +$('capacity').max;
    $('capacity').style.setProperty('--cursor', (100 * (cap-lo) / Math.max(hi-lo,1)) + '%');
    $('capacity').setAttribute('aria-valuetext',fmt(cap)+' '+u);
    label('small',fmt(lo));
    label('large',fmt(hi));
    label('saving',percent(result.input,result.planned));
    label('phrase', proxy ? tr('less uncached input (bytes)','未复用字节降幅') : tr('fewer tokens to compute','待计算 token 降幅'));
    const target = W.capacityFor(d,d.total - result.planned);
    if (result.keep) {
      label('explain', tr('No predicted gain at this budget. The input order is preserved.','当前容量下没有预计收益，保留原顺序。'));
    } else {
      label('explain', fmt(result.input - result.planned) + ' ' + u + tr(' of repeated work avoided. ',' 的重复计算可省。') +
        (target === null ? tr('This reuse is unreachable in the input order.','原序无法达到同等复用。') :
          tr('The input order needs ','原顺序需 ') + fmt(target) + ' ' + u + tr(' of capacity to match.',' 容量才能达到相同复用。')));
    }
    const peak = W.saturation(d.before,d.block_size,lo);
    const peakAfter = W.saturation(d.after,d.block_size,lo);
    const unlimited = W.replay(d, Math.max(peak,peakAfter));
    let line;
    if (!unlimited.keep) {
      line = tr('These orders differ even with unlimited capacity because the final token is recomputed.','由于每次需要重算最后一个 token，即使容量无限，两种顺序也有差异。');
    } else {
      line = tr('The input order reaches its reuse ceiling at ','输入顺序在容量达到 ') + fmt(peak) + ' ' + u +
        tr('. The proposed order reaches its own at ',' 时达到复用上限。候选顺序在 ') + fmt(peakAfter) + ' ' + u + tr('.',' 时达到自身上限。');
    }
    label('curveText', line + (proxy ? tr(' These are UTF-8 bytes, not tokenizer or KV memory units.',' 这里计算 UTF-8 字节，不能直接换算成 token 或显存。') :
        tr(' Actual GPU memory also depends on concurrency and decoding.',' 实际显存需求还取决于并发量和解码长度。')));
    $('exports').hidden = !imported;
    breakdown();
    label('note',tr('Save both files before you run. Return one result per scheduled row. Keep private inputs private.','执行前请同时保存两个文件。结果须与执行顺序逐行对应，请妥善保护原始输入。'));
    plot();
  }
  function initialize() {
    const b = d.block_size, min = W.minimum(d);
    const hi = Math.max(min+b, d.capacity, W.saturation(d.before,b,min), W.saturation(d.after,b,min));
    const control = $('capacity');
    control.min = min;
    control.max = Math.ceil(hi / b) * b;
    control.step = b;
    control.value = Math.floor(d.capacity / b) * b;
    curveCache = null;
    refresh();
  }
  function showError(code) {
    errorCode = code;
    $('error').hidden = !code;
    const messages = {
      size: tr('Use a smaller file or the CLI. Limit: 10 MiB, 20,000 rows, 2M input units and 400k blocks.','请缩小文件或用 CLI。最多 10 MiB、2 万行、200 万输入单位和 40 万块。'),
      invalid: tr('Expected one valid UTF-8 JSON object per line, with unique field names.','每行须为有效的 UTF-8 JSON 对象，不能有重名字段。'),
      format: tr('Use only token arrays or only nonempty prompt strings. For messages use the CLI.','请统一使用 token 数组或非空 prompt 字符串。对话请用 CLI。'),
      domain: tr('Use simple text or integer domain fields, or try the CLI.','隔离字段仅支持字符串或整数，复杂结构请用 CLI。')
    };
    label('error',code ? messages[code] || messages.invalid : '');
  }
  function load(text, isSample) {
    try {
      const parsed = W.parseFile(text,+$('block').value,+$('window').value);
      d = parsed.data;
      imported = parsed.lines;
      sample = isSample;
      initialize();
      $('importer').close();
      $('lab').scrollIntoView({block:'start'});
    } catch (e) { showError(e.message); }
  }
  async function read(file) {
    if (!file) return;
    if (file.size > 10 * 1024 * 1024) { showError('size'); return; }
    try {
      const data = await file.arrayBuffer();
      if (!$('importer').open) return;
      load(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(data), false);
    } catch { showError('invalid'); }
  }
  function save(name, data) {
    const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data],{type:'application/octet-stream'}));
    const a = document.createElement('a');
    a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  $('saveCard').onclick = () => {
    const failed = () => label('cardHint',tr('Unable to save PNG in this browser.','此浏览器无法保存 PNG。'));
    label('cardHint',tr(en.cardHint,zh.cardHint));
    try {
      const canvas = comparisonCard({
        requests:d.requests, capacity:cap, total:d.total,
        input:result.input, planned:result.planned, bytes:d.unit==='bytes', zh:chinese,
        example:isSite && !imported ? (large ? 'large' : 'small') : ''
      });
      canvas.toBlob(blob => blob ? save('warmbatch-estimate.png',blob) : failed(), 'image/png');
    } catch { failed(); }
  };
  $('saveOrder').onclick = () => save('warmbatch.jsonl', result.order.map(i=>imported[i]).join('\n')+'\n');
  $('saveMap').onclick = () => save('warmbatch.map.json', JSON.stringify({format:'warmbatch/1',order:result.order})+'\n');
  // Only the public example and language are reflected in a shareable link.
  function rememberView() {
    if (!isSite || !/^https?:$/.test(location.protocol)) return;
    const hash = large ? (chinese ? '#zh-7b' : '#7b') : (chinese ? '#zh' : '#en');
    if (location.hash !== hash) history.replaceState(null, '', hash);
  }
  $('lang').onclick = () => { chinese = !chinese; language(); refresh(); rememberView(); };
  $('capacity').oninput = refresh;
  $('curve').onclick = event => {
    const box = $('curve').getBoundingClientRect(), slider = $('capacity');
    const x = ((event.clientX - box.left) * 520 / box.width - 60) / 440;
    const value = +slider.min + Math.max(0, Math.min(x, 1)) * (+slider.max - +slider.min);
    slider.value = Math.round(value / d.block_size) * d.block_size;
    refresh();
  };
  $('default').onclick = () => { $('capacity').value = Math.floor(d.capacity/d.block_size)*d.block_size; refresh(); };
  $('play').onclick = play;
  function reset() {
    d = selected(); imported = null; sample = false; $('file').value=''; initialize();
  }
  function selectModel(big) {
    if (large === big && !imported) return;
    large = big;
    language();
    rememberView();
    if (!imported) reset();
    else refresh();
  }
  window.addEventListener('hashchange', () => {
    if (!isSite || !['#en','#zh','#7b','#zh-7b'].includes(location.hash)) return;
    chinese = location.hash.startsWith('#zh');
    const big = location.hash.endsWith('7b');
    if (big !== large) selectModel(big);
    else { language(); refresh(); }
  });
  $('smallModel').onclick = () => selectModel(false);
  $('largeModel').onclick = () => selectModel(true);
  $('reset').onclick = reset;
  $('load').onclick = () => { showError(''); $('file').value=''; $('importer').showModal(); };
  $('close').onclick = () => $('importer').close();
  $('file').onchange = e => read(e.target.files[0]);
  $('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
  $('drop').ondragleave = () => $('drop').classList.remove('over');
  $('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('over'); read(e.dataTransfer.files[0]); };
  $('example').onclick = () => {
    const lines = [];
    for (let i=0; i<8; i++) for (let j=0; j<8; j++) {
      lines.push(JSON.stringify({custom_id:'doc-'+j+'-q-'+i,prompt_token_ids:[...Array(256).fill(42+j),84+i]}));
    }
    load(lines.join('\n'), true);
  };
  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('commands').textContent);
      label('copy',tr('Copied','已复制'));
    } catch {
      const range = document.createRange(); range.selectNodeContents($('commands'));
      const sel = getSelection(); sel.removeAllRanges(); sel.addRange(range);
      label('copy',tr('Selected','已选中'));
    }
    setTimeout(()=>label('copy',tr(en.copy,zh.copy)),2000);
  };
  language();
  initialize();
})();
