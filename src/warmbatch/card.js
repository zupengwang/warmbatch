/* Export totals only. Draw locally with system fonts, without taking a DOM screenshot. */
'use strict';
function comparisonCard({requests, capacity, total, input, planned, bytes, zh, example}) {
  const canvas = document.createElement('canvas');
  canvas.width = 1200;
  canvas.height = 630;
  const c = canvas.getContext('2d');
  if (!c) throw Error('canvas unavailable');
  const tr = (en, cn) => zh ? cn : en;
  const fmt = n => n.toLocaleString('en-US');
  const sans = '"Helvetica Neue", Arial, "PingFang SC", "Microsoft YaHei", sans-serif';
  const mono = '"SFMono-Regular", Consolas, "Liberation Mono", monospace';
  const paper = '#f7faf3', grey = '#bdd1c9', green = '#a4e5bf', orange = '#ff8152';
  const limit = (v, low, high) => Math.min(high,Math.max(low,v));
  const text = (value, x, y, size, color, weight, right, width, family=sans) => {
    c.fillStyle = color;
    c.textAlign = right ? 'right' : 'left';
    c.font = weight + ' ' + size + 'px ' + family;
    c.fillText(value, x, y, width);
  };
  function rule(y) {
    c.fillStyle = '#3d5750';
    c.fillRect(60,y,1080,1);
  }
  c.fillStyle = '#152b27';
  c.fillRect(0,0,1200,630);
  c.save();
  c.translate(60,43); c.scale(1.18,1.18);
  c.fillStyle = orange;
  c.fill(new Path2D('M0 5h6l5.5 16L15 11l-2-6h6l5.5 16L30 5h6l-8.2 23h-6.5L18 19l-3.2 9H8.2z'));
  c.restore();
  text('WarmBatch',115,74,32,paper,700,false,300);
  const origin = ({small:'Qwen2.5-1.5B · SQuAD',large:'Qwen2.5-7B · SQuAD'})[example] || '';
  const badge = tr('SERIAL LRU ESTIMATE', '串行 LRU 模拟');
  text(origin ? origin+'   /   '+badge : badge,1140,72,22,grey,500,true,740,mono);
  rule(109);
  const ratio = (100 * (input - planned) / input).toFixed(1) + '%';
  const unit = bytes ? tr('bytes','字节') : 'tokens';
  const heading = bytes ? tr('less uncached input','待计算字节降幅') : tr('fewer tokens to compute','待计算 token 降幅');
  text(ratio,56,226,108,green,700,false,363);
  text(heading,441,201,46,paper,600,false,688);
  const label = bytes ? tr('UTF-8 proxy','UTF-8 字节粗估') : tr('KV budget','缓存容量');
  text(fmt(requests) + tr(' requests',' 条请求')+'   /   '+label+' '+fmt(capacity)+' '+unit,
       443,240,22,grey,500,false,690);
  function bar(name, n, y) {
    text(name,60,y,26,paper,600,false,360);
    text(fmt(n) + ' / ' + fmt(total) + ' ' + unit,1140,y,23,grey,500,true,666,mono);
    const cells = 54, width = 16;
    for (let i = 0; i < cells; i++) {
      const hot = limit(cells*n/total-i,0,1);
      const x = 60 + i * 20;
      c.save();
      c.beginPath();
      if (c.roundRect) c.roundRect(x,y+18,width,41,3);
      else c.rect(x,y+18,width,41);
      c.clip();
      c.fillStyle = green; c.fillRect(x,y+18,width,41);
      c.fillStyle = orange; c.fillRect(x,y+18,width*hot,41);
      c.restore();
    }
  }
  bar(tr('Input order','输入顺序'),input,308);
  bar('WarmBatch',planned,427);
  rule(526);
  c.fillStyle = orange; c.fillRect(60,568,16,16);
  text(tr('Compute','需计算'),89,583,22,grey,500,false,160);
  c.fillStyle = green; c.fillRect(250,568,16,16);
  text(tr('Reuse','可复用'),279,583,22,grey,500,false,160);
  text('github.com/zupengwang/warmbatch',1140,583,22,paper,500,true,630,mono);
  return canvas;
}
