// The viewer page, taken from the Python implementation's evaluated string
// (not its source text: the original is a non-raw triple-quoted literal, so
// its \\u escapes are resolved by the interpreter before they reach the page).
// `/*DATA*/null` is replaced with the serialized profile at render time.
static const char* kViewHtml = R"VIEWHTML(<!doctype html>
<html><head><meta charset="utf-8"><title>gpuperf view</title>
<style>
  :root { --bg:#14181d; --fg:#d6d6d6; --dim:#7d8590; --bar:rgba(70,130,210,.28);
          --hl:#1f2630; --acc:#58a6ff; --gpu:#7ec97e; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.55 ui-monospace,Menlo,Consolas,monospace; }
  input, button { font-size:inherit; font-family:inherit; }
  header { padding:8px 14px; border-bottom:1px solid #2a3038; }
  header b { color:var(--acc); }
  header .meta { color:var(--dim); margin-top:2px; }
  nav { display:flex; gap:2px; padding:6px 14px 0; border-bottom:1px solid #2a3038; }
  .tab { padding:5px 14px; cursor:pointer; color:var(--dim);
         border:1px solid transparent; border-bottom:none; border-radius:6px 6px 0 0; }
  .tab.on { color:var(--fg); background:var(--hl); border-color:#2a3038; }
  .bar-ctl { display:flex; gap:8px; align-items:center; padding:8px 14px; }
  input[type=text] { background:#0d1117; color:var(--fg); border:1px solid #2a3038;
         border-radius:6px; padding:4px 8px; width:320px; outline:none; }
  input[type=text]:focus { border-color:var(--acc); }
  button { background:var(--hl); color:var(--fg); border:1px solid #2a3038;
         border-radius:6px; padding:4px 10px; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  .pane { display:none; padding:4px 0 40px; }
  .pane.on { display:block; }
  .row { display:flex; align-items:baseline; white-space:nowrap; cursor:pointer;
         padding-right:14px; }
  .row:hover { filter:brightness(1.35); }
  .tw  { width:18px; color:var(--dim); flex:none; text-align:center; }
  .pct { width:64px; flex:none; text-align:right; color:var(--acc); }
  .ms  { width:92px; flex:none; text-align:right; color:var(--dim); }
  .nm  { margin-left:10px; overflow:hidden; text-overflow:ellipsis; }
  .nm.gpu { color:var(--gpu); }
  .nm .loc { color:var(--dim); }
  .hit { background:#7d5a1e; border-radius:3px; }
  .frow { display:flex; white-space:nowrap; cursor:pointer; align-items:baseline;
          padding-right:14px; }
  .frow:hover { background:var(--hl); }
  .fh { color:var(--dim); border-bottom:1px solid #2a3038; position:sticky; top:0;
        background:var(--bg); user-select:none; }
  .fh:hover { background:var(--bg); }
  .c-tw { width:24px; flex:none; text-align:center; color:var(--dim); }
  .c-ch, .c-self { width:84px; flex:none; text-align:right; }
  .more { color:var(--acc); cursor:pointer; padding:6px 0 6px 24px; }
  .more:hover { text-decoration:underline; }
  .c-cmd { width:110px; flex:none; padding-left:14px; overflow:hidden;
           text-overflow:ellipsis; color:var(--dim); }
  .c-mod { width:200px; flex:none; padding-left:14px; overflow:hidden;
           text-overflow:ellipsis; color:var(--dim); }
  .c-sym { flex:1; padding-left:14px; overflow:hidden; text-overflow:ellipsis; }
  .c-sym.gpu { color:var(--gpu); }
  .c-sym .tag { color:var(--acc); }
  .hi { color:#ff7b72; } .mid { color:#7ec97e; } .lo { color:var(--dim); }
  #evtog button.on, #grptog button.on { border-color:var(--acc); color:var(--acc); }
  .nocpu #evtog, .nocpu .c-cpu { display:none; }
  .onecmd .c-cmd { display:none; }
  #flamebox { position:relative; margin:8px 14px; }
  .fr { position:absolute; height:17px; border-radius:2px; overflow:hidden;
        color:#10131a; padding:0 3px; cursor:pointer; white-space:nowrap; }
  .fr:hover { filter:brightness(1.2); }
  kbd { background:var(--hl); border:1px solid #2a3038; border-radius:3px;
        padding:0 4px; color:var(--dim); }
</style></head><body>
<header>
  <span id="evtog" style="float:right">
    <button data-ev="g" class="on">GPU time</button>
    <button data-ev="c">CPU time</button>
  </span>
  <b>gpuperf view</b> — <span id="hdr-in"></span>
  <div class="meta" id="hdr-meta"></div>
</header>
<nav>
  <div class="tab on" data-pane="tree-pane">Callchain</div>
  <div class="tab" data-pane="flat-pane">Flat</div>
  <div class="tab" data-pane="flame-pane">Flamegraph</div>
</nav>

<div class="pane on" id="tree-pane">
  <div class="bar-ctl">
    <input type="text" id="q" placeholder="filter symbols…">
    <button id="exp">expand all (e)</button>
    <button id="col">collapse all (c)</button>
    <span style="color:var(--dim)">click a row to fold/unfold · <kbd>e</kbd>/<kbd>c</kbd></span>
  </div>
  <div id="tree"></div>
</div>

<div class="pane" id="flat-pane">
  <div class="bar-ctl">
    <span id="grptog"><button data-g="sym" class="on">Symbol</button><button
      data-g="par">Parent</button></span>
    <input type="text" id="fq" placeholder="filter symbols…  (태그로도 필터: G-k, G-io, G-w, py, k)">
    <span style="color:var(--dim)"><kbd>[.]</kbd> native · <kbd>[k]</kbd> OS kernel ·
      <kbd>[py]</kbd> Python · <kbd>[G-k]</kbd> GPU kernel · <kbd>[G-io]</kbd> memcpy/memset ·
      <kbd>[G-w]</kbd> GPU-wait 귀속 · <kbd>+</kbd> = 콜체인 펼치기 (%는 해당 심볼 기준)</span></div>
  <div class="frow fh" id="flat-hd">
    <span class="c-tw"></span>
    <span class="c-ch" data-k="gpu">GPU</span>
    <span class="c-ch c-cpu" data-k="cpu">CPU</span>
    <span class="c-self" data-k="self">Self</span>
    <span class="c-cmd" data-k="cmd">Command</span>
    <span class="c-mod" data-k="mod">Shared Object</span>
    <span class="c-sym" data-k="sym">Symbol</span>
  </div>
  <div id="flat"></div>
</div>

<div class="pane" id="flame-pane">
  <div class="bar-ctl">
    <button id="freset" style="display:none">reset zoom</button>
    <span style="color:var(--dim)">click a frame to zoom</span>
  </div>
  <div id="flamebox"></div>
</div>

<script>
const D = /*DATA*/null;
const T = D.total;
const F = D.frames;
const ms = v => (v/1e6).toFixed(v >= 1e7 ? 1 : 3);

const TC = D.totalCpu || 0;
if (!TC) document.body.classList.add('nocpu');
if (new Set(D.samples.map(s => s.cmd)).size <= 1)
  document.body.classList.add('onecmd');

// per-event callchain trees: g = GPU time (CUPTI), c = CPU time (perf)
function buildTree(evt){
  const root = {n:'all', v:0, cm:new Map()};
  for (const s of D.samples){
    if (s.e !== evt) continue;
    root.v += s.v;
    let lvl = root;
    for (const id of s.f){
      const nm = F[id].l;
      let n = lvl.cm.get(nm);
      if (!n) { n = {n:nm, v:0, cm:new Map()}; lvl.cm.set(nm, n); }
      n.v += s.v;
      lvl = n;
    }
  }
  (function fin(n){ n.c = [...n.cm.values()].sort((a,b) => b.v - a.v);
                    delete n.cm; n.c.forEach(fin);
                    n._open = root.v > 0 && n.v/root.v >= 0.05; })(root);
  return root;
}
const TREES = {g: buildTree('g'), c: buildTree('c')};
let ev = 'g';
const curTree = () => TREES[ev];
const curTotal = () => (ev === 'g' ? T : TC) || 1;

document.getElementById('hdr-in').textContent = D.input;
document.getElementById('hdr-meta').textContent =
  D.records + ' GPU records · ' + D.stacks + ' unique launch stacks · GPU time ' +
  ms(T) + ' ms' + (D.totalCpu ? ' · CPU time ' + ms(D.totalCpu) + ' ms (perf)' : '') +
  ' · ' + D.gpus.map(g => (g.dev >= 1000 ? 'NPU' + (g.dev - 1000) : 'GPU' + g.dev) + ' ' +
  (100*g.busy/g.wall).toFixed(1) + '% util').join(' · ');
document.querySelectorAll('#evtog button').forEach(b => b.onclick = () => {
  ev = b.dataset.ev;
  froot = null;
  document.querySelectorAll('#evtog button').forEach(x =>
    x.classList.toggle('on', x === b));
  renderTree();
  if (document.getElementById('flame-pane').classList.contains('on')) renderFlame();
});

// ------------------------------------------------------------------- tabs
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.remove('on'));
  document.querySelectorAll('.pane').forEach(x => x.classList.remove('on'));
  t.classList.add('on');
  document.getElementById(t.dataset.pane).classList.add('on');
  if (t.dataset.pane === 'flame-pane') renderFlame();
});

// ------------------------------------------------------------------- tree
let query = '';
const treeEl = document.getElementById('tree');

function renderTree(){
  const sub = n => n.n.toLowerCase().includes(query) || n.c.some(sub);
  const frag = document.createDocumentFragment();
  function walk(n, depth){
    if (query && !sub(n)) return;
    const p = 100*n.v/curTotal();
    const row = document.createElement('div');
    row.className = 'row';
    row.style.background =
      'linear-gradient(to right, var(--bar) ' + p + '%, transparent ' + p + '%)';
    row.style.paddingLeft = (depth*18 + 6) + 'px';
    const tw = document.createElement('span');
    tw.className = 'tw';
    tw.textContent = n.c.length ? (n._open ? '\u25be' : '\u25b8') : '\u00b7';
    const pc = document.createElement('span');
    pc.className = 'pct'; pc.textContent = p.toFixed(2) + '%';
    const tm = document.createElement('span');
    tm.className = 'ms'; tm.textContent = ms(n.v) + 'ms';
    const nm = document.createElement('span');
    nm.className = 'nm' + (/^\[(GPU|NPU)/.test(n.n) ? ' gpu' : '');
    const m = n.n.match(/^(.*?)(  \(.*\))?$/);
    nm.textContent = m[1];
    if (m[2]) { const l = document.createElement('span');
                l.className = 'loc'; l.textContent = m[2]; nm.appendChild(l); }
    if (query && n.n.toLowerCase().includes(query)) nm.classList.add('hit');
    nm.title = n.n;
    row.append(tw, pc, tm, nm);
    row.onclick = () => { if (n.c.length) { n._open = !n._open; renderTree(); } };
    frag.appendChild(row);
    if (n._open || (query && n.c.some(sub))) n.c.forEach(c => walk(c, depth+1));
  }
  curTree().c.forEach(c => walk(c, 0));
  treeEl.replaceChildren(frag);
}

function setAll(n, o){ n._open = o; n.c.forEach(c => setAll(c, o)); }
document.getElementById('exp').onclick = () => { setAll(curTree(), true); renderTree(); };
document.getElementById('col').onclick = () => { setAll(curTree(), false); renderTree(); };
document.getElementById('q').oninput = e => {
  query = e.target.value.toLowerCase(); renderTree(); };
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'e') { setAll(curTree(), true); renderTree(); }
  if (e.key === 'c') { setAll(curTree(), false); renderTree(); }
});

// ------------------------------------------------------------------- flat
// perf-report-style rows: every symbol (CPU and GPU) with inclusive overhead
// per event (GPU% of GPU time, CPU% of CPU time), expandable to caller chains
const FLAT = (() => {
  const rows = new Map();
  for (const s of D.samples){
    const seen = new Set();
    const gpu = s.e === 'g';
    s.f.forEach((id, i) => {
      const k = s.cmd + '\u0000' + id;
      let r = rows.get(k);
      if (!r) { r = {cmd:s.cmd, id, ig:0, ic:0, sg:0, sc:0, n:0, hc:false,
                     open:false, cal:null};
                rows.set(k, r); }
      if (i > 0) r.hc = true;
      if (!seen.has(k)) { if (gpu) r.ig += s.v; else r.ic += s.v; seen.add(k); }
    });
    const r = rows.get(s.cmd + '\u0000' + s.f[s.f.length-1]);
    if (gpu) { r.sg += s.v; r.n += s.n; } else r.sc += s.v;
  }
  return [...rows.values()];
})();
// perf --sort parent 방식: 각 샘플을 호출자 하나(가장 깊은 [py] 프레임, 없으면
// 가장 깊은 native 프레임)에 귀속 — 파티션이라 inclusive 중복 집계가 없다
const PARENT = D.samples.map(s => {
  let py = -1, cpu = -1;
  s.f.forEach((id, i) => {
    const f = F[id];
    if (f.t === 'py') py = i;
    else if (f.t === '.' && f.m !== 'cuda-api' && f.m !== 'npu-api') cpu = i;
  });
  return py >= 0 ? py : cpu;
});
const PFLAT = (() => {
  const rows = new Map();
  D.samples.forEach((s, si) => {
    const i = PARENT[si];
    const id = i >= 0 ? s.f[i] : -1;
    const k = s.cmd + '\u0000' + id;
    let r = rows.get(k);
    if (!r) { r = {cmd:s.cmd, id, ig:0, ic:0, sg:0, sc:0, n:0, hc:true,
                   open:false, cal:null, parent:true};
              rows.set(k, r); }
    if (s.e === 'g') { r.ig += s.v; r.n += s.n; } else r.ic += s.v;
  });
  return [...rows.values()];
})();
let grp = 'sym';
const fInfo = r => F[r.id] || {l:'[unknown parent]', m:'?', t:'.'};

let sortKey = 'gpu', sortAsc = false, flatQuery = '', flatLimit = 100;
const keyOf = r => ({gpu:r.ig, cpu:r.ic, self:r.sg + r.sc, cmd:r.cmd,
                     mod:fInfo(r).m, sym:fInfo(r).l})[sortKey];
const pcls = p => p >= 5 ? 'hi' : p >= 0.5 ? 'mid' : 'lo';

// what a parent spent its time on: callee subtree below the parent frame
function calleeTree(r){
  const root = {v:0, c:new Map()};
  D.samples.forEach((s, si) => {
    const i = PARENT[si];
    if (s.cmd !== r.cmd || (i >= 0 ? s.f[i] : -1) !== r.id) return;
    root.v += s.v;
    let lvl = root;
    for (let j = i + 1; j < s.f.length; j++){
      let n = lvl.c.get(s.f[j]);
      if (!n) { n = {v:0, c:new Map(), _open:false}; lvl.c.set(s.f[j], n); }
      n.v += s.v;
      lvl = n;
    }
  });
  return root;
}

function callerTree(r){
  const root = {v:0, c:new Map()};
  for (const s of D.samples){
    if (s.cmd !== r.cmd) continue;
    const i = s.f.indexOf(r.id);
    if (i < 0) continue;
    root.v += s.v;
    let lvl = root;
    for (let j = i-1; j >= 0; j--){
      let n = lvl.c.get(s.f[j]);
      if (!n) { n = {v:0, c:new Map(), _open:false}; lvl.c.set(s.f[j], n); }
      n.v += s.v;
      lvl = n;
    }
  }
  return root;
}

function span(cls, txt){
  const s = document.createElement('span');
  s.className = cls; s.textContent = txt;
  return s;
}

function renderFlat(){
  const el = document.getElementById('flat');
  const rows = (grp === 'par' ? PFLAT : FLAT).filter(r =>
      (fInfo(r).l + ' ' + fInfo(r).m + ' [' + fInfo(r).t + '] ' + r.cmd)
        .toLowerCase().includes(flatQuery))
    .sort((a,b) => {
      const x = keyOf(a), y = keyOf(b);
      const c = typeof x === 'string' ? x.localeCompare(y) : x - y;
      return sortAsc ? c : -c;
    });
  const frag = document.createDocumentFragment();
  for (const r of rows.slice(0, flatLimit)){
    const f = fInfo(r);
    const row = document.createElement('div');
    row.className = 'frow';
    row.appendChild(span('c-tw', r.hc ? (r.open ? '\u2212' : '+') : ' '));
    const pg = 100*r.ig/(T || 1), pc = TC ? 100*r.ic/TC : 0;
    const ps = r.sg ? 100*r.sg/(T || 1) : (TC ? 100*r.sc/TC : 0);
    row.appendChild(span('c-ch ' + pcls(pg), r.ig ? pg.toFixed(2) + '%' : ''));
    row.appendChild(span('c-ch c-cpu ' + pcls(pc), r.ic ? pc.toFixed(2) + '%' : ''));
    row.appendChild(span('c-self ' + pcls(ps), (r.sg || r.sc) ? ps.toFixed(2) + '%' : ''));
    row.appendChild(span('c-cmd', r.cmd));
    const mod = span('c-mod', f.m); mod.title = f.m;
    row.appendChild(mod);
    const sym = span('c-sym' + (/^[GN]-/.test(f.t) ? ' gpu' : ''), '');
    sym.appendChild(span('tag', '[' + f.t + '] '));
    sym.appendChild(document.createTextNode(
      /^[GN]-/.test(f.t) ? f.l.replace(/^\[(GPU|NPU)\] /, '') : f.l));
    sym.title = f.l;
    row.appendChild(sym);
    row.onclick = () => {
      if (!r.hc) return;
      r.open = !r.open;
      if (r.open && !r.cal) r.cal = r.parent ? calleeTree(r) : callerTree(r);
      renderFlat();
    };
    frag.appendChild(row);
    if (r.open && r.cal) renderCal(r.cal, 1, frag, r.ig + r.ic);
  }
  if (rows.length > flatLimit){
    const m = document.createElement('div');
    m.className = 'more';
    m.textContent = '\u2026 ' + (rows.length - flatLimit) + '개 더 있음 \u2014 전체 보기';
    m.onclick = () => { flatLimit = Infinity; renderFlat(); };
    frag.appendChild(m);
  } else if (flatLimit === Infinity && rows.length > 100){
    const m = document.createElement('div');
    m.className = 'more';
    m.textContent = '상위 100개만 보기';
    m.onclick = () => { flatLimit = 100; renderFlat(); };
    frag.appendChild(m);
  }
  el.replaceChildren(frag);
}

function renderCal(node, depth, frag, base){
  const kids = [...node.c.entries()].sort((a,b) => b[1].v - a[1].v);
  for (const [id, n] of kids){
    const row = document.createElement('div');
    row.className = 'frow';
    row.style.paddingLeft = (depth*22) + 'px';
    row.appendChild(span('c-tw', n.c.size ? (n._open ? '\u2212' : '+') : '\u00b7'));
    const p = 100*n.v/(base || 1);
    row.appendChild(span('c-ch ' + pcls(p), p.toFixed(2) + '%'));
    const nm = span('nm', F[id].l);
    nm.title = F[id].l;
    nm.style.marginLeft = '14px';
    row.appendChild(nm);
    row.onclick = e => {
      e.stopPropagation();
      if (n.c.size) { n._open = !n._open; renderFlat(); }
    };
    frag.appendChild(row);
    if (n._open) renderCal(n, depth+1, frag, base);
  }
}

document.querySelectorAll('#flat-hd [data-k]').forEach(h => h.onclick = () => {
  const k = h.dataset.k;
  if (k === sortKey) sortAsc = !sortAsc;
  else { sortKey = k; sortAsc = (k === 'cmd' || k === 'mod' || k === 'sym'); }
  renderFlat();
});
document.getElementById('fq').oninput = e => {
  flatQuery = e.target.value.toLowerCase(); renderFlat(); };
document.querySelectorAll('#grptog button').forEach(b => b.onclick = () => {
  grp = b.dataset.g;
  document.querySelectorAll('#grptog button').forEach(x =>
    x.classList.toggle('on', x === b));
  renderFlat();
});
renderFlat(); renderTree();

// ------------------------------------------------------------------- flame
let froot = null;
function renderFlame(){
  const el = document.getElementById('flamebox');
  el.replaceChildren();
  const root = froot || curTree();
  const depthOf = n => 1 + Math.max(0, ...n.c.map(depthOf));
  const H = 18, W = el.clientWidth || 1200;
  el.style.height = (depthOf(root)*H) + 'px';
  function color(name){
    let h = 0; for (const ch of name) h = (h*31 + ch.charCodeAt(0)) >>> 0;
    if (name.startsWith('[GPU')) return 'hsl(' + (100+h%40) + ',50%,' + (52+h%12) + '%)';
    if (name.startsWith('[NPU')) return 'hsl(' + (205+h%30) + ',55%,' + (55+h%12) + '%)';
    if (/Launch|Memcpy|Memset/.test(name))
      return 'hsl(' + (42+h%16) + ',75%,' + (55+h%10) + '%)';
    return 'hsl(' + (8+h%26) + ',65%,' + (58+h%12) + '%)';
  }
  function lay(n, x0, x1, depth){
    const w = x1 - x0;
    if (w < 0.8) return;
    const d = document.createElement('div');
    d.className = 'fr';
    d.style.cssText = 'left:' + x0 + 'px;width:' + Math.max(w-1, .5) + 'px;top:' +
      depth*H + 'px;background:' + color(n.n);
    d.title = n.n + ' \u2014 ' + ms(n.v) + ' ms (' +
      (100*n.v/curTotal()).toFixed(2) + '% of total)';
    if (w > 40) d.textContent = n.n;
    d.onclick = () => { froot = n === curTree() ? null : n; renderFlame(); };
    el.appendChild(d);
    let cx = x0;
    for (const c of n.c) { const cw = c.v/n.v*w; lay(c, cx, cx+cw, depth+1); cx += cw; }
  }
  lay(root, 0, W, 0);
  const rst = document.getElementById('freset');
  rst.style.display = froot ? '' : 'none';
  rst.onclick = () => { froot = null; renderFlame(); };
}
addEventListener('resize', () => {
  if (document.getElementById('flame-pane').classList.contains('on')) renderFlame();
});
</script></body></html>
)VIEWHTML";
