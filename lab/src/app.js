/* App: state, chapters, steppers, math switch, Ask (Claude), dictation, read-aloud, saved questions. */
{
  'use strict';
  const E = window.Engine, LAB = window.LAB, FIG = window.FIG, FH = window.FIGH;
  const $ = (s, r) => (r || document).querySelector(s), $$ = (s, r) => [...(r || document).querySelectorAll(s)];
  const esc = FH.esc, fmt = FH.fmt;
  const RES = [[640, 360, '360p'], [854, 480, '480p'], [1280, 720, '720p'], [1920, 1080, '1080p']];
  const st = { width: 640, height: 360, duration: 10, srcFps: 30, fps: 2, math: false,
               question: 'Track the red car: give its ID and box in every frame.' };
  let plan, plan3, V;
  const ms = {}; // per-chapter { step, sel }
  LAB.MODS.forEach(m => { ms[m.id] = { step: m.steps.length - 1, sel: {} }; });

  function compute() {
    const qn = FH.qTokens(st.question).length;
    const o = { width: st.width, height: st.height, duration: st.duration, srcFps: st.srcFps, fps: st.fps, textBefore: 14, textAfter: qn + 5 };
    plan = E.videoPlan(Object.assign({ model: 'q25' }, o));
    plan3 = E.videoPlan(Object.assign({ model: 'q3' }, o));
    const p = plan, cost = E.vitCost(p);
    const perSec = E.videoPlan(Object.assign({ model: 'q25' }, o, { duration: st.duration + 1 })).kvBytes - p.kvBytes;
    V = {
      dur: st.duration, srcFps: st.srcFps, fps: st.fps, W: p.width, H: p.height, total: fmt(p.totalFrames), n: fmt(p.nframes),
      sfps: p.sampleFps.toFixed(2), rw: p.rw, rh: p.rh, gT: p.gridT, gH: p.gridH, gW: p.gridW, lH: p.llmH, lW: p.llmW,
      pSlice: fmt(p.gridH * p.gridW), patches: fmt(p.patches), tSlice: fmt(p.tokensPerSlice), vtok: fmt(p.videoTokens),
      seq: fmt(p.seqLen), kv: E.fmtBytes(p.kvBytes), sps: p.secondPerGrid.toFixed(2), tlast: p.tPos[p.tPos.length - 1],
      next: p.nextOfficial, nextTf: p.nextTf524, win: cost.windows, full: fmt(cost.fullPairs), wpairs: fmt(cost.windowPairs),
      ratio: (cost.fullPairs / cost.windowPairs).toFixed(1), raw: FH.fmtBig(p.totalFrames * p.width * p.height * 3),
      weights: (E.MODELS.q25.params.total * 2 / 2 ** 30).toFixed(1) + ' GiB', perSec: E.fmtBytes(Math.max(0, perSec)),
      attnP: '9.44 million', mlpP: '67.6 million'
    };
  }
  const fill = s => s.replace(/\{\{(\w+)\}\}/g, (_, k) => (V[k] != null ? esc(String(V[k])) : '?'));

  /* ---------------- KaTeX */
  const K = () => window.katex;
  function tex(el, s, display) {
    if (!K()) { el.textContent = s; el.classList.add('rawtex'); return; }
    try { K().render(s, el, { displayMode: !!display, throwOnError: false, strict: false }); } catch (e) { el.textContent = s; }
  }

  /* ---------------- build chapters */
  function buildNav() {
    let h = '';
    LAB.PARTS.forEach(pt => {
      h += `<span class="pn">${pt.id} · ${esc(pt.name)}</span>`;
      LAB.MODS.filter(m => m.part === pt.id).forEach(m => { h += `<a href="#m-${m.id}" data-nav="${m.id}">${m.num}</a>`; });
    });
    $('#chapnav').innerHTML = h;
  }
  function buildChapters() {
    const root = $('#chapters');
    let h = '', part = '';
    LAB.MODS.forEach(m => {
      if (m.part !== part) { part = m.part; const P = LAB.PARTS.find(x => x.id === part); h += `<div class="partband" id="part-${part}"><span>Part ${part}</span><b>${esc(P.name)}</b></div>`; }
      h += `<section class="mod" id="m-${m.id}" data-id="${m.id}">
        <header class="mh"><span class="num">${m.num}</span><h2>${esc(m.title)}</h2></header>
        <p class="take">${esc(m.take)}</p>
        <div class="mgrid">
          <div class="figcol">
            <div class="stepbar"><button class="build" data-build="${m.id}" aria-label="Build the diagram step by step">Build ▸</button>
              <ol class="steps">${m.steps.map((s, i) => `<li><button data-step="${i}" data-mod="${m.id}"><span>${i + 1}</span> ${esc(s[0])}</button></li>`).join('')}</ol></div>
            <p class="stepcap" aria-live="polite"></p>
            <div class="figure" data-fig="${m.id}"></div>
          </div>
          <div class="textcol">
            <div class="body"></div>
            <div class="mathbox"${st.math ? '' : ' hidden'}>${m.math.map((mb, i) => `<div class="mb"><p class="mname">${esc(mb.name)}</p><div class="tex disp" data-tex="${esc(mb.tex)}"></div>
              <dl class="where">${mb.where.map(w => `<div><dt>${w[0] ? `<span class="tex il" data-tex="${esc(w[0])}"></span>` : ''}</dt><dd>${/\\/.test(w[1]) ? `<span class="tex il" data-tex="${esc(w[1])}"></span>` : esc(w[1])}</dd></div>`).join('')}</dl>
              <p class="exl">Worked example · your settings</p><div class="tex ex" data-ex="${m.id}:${i}"></div></div>`).join('')}</div>
            <div class="acts"><button data-listen="${m.id}" hidden>Listen</button><button data-askabout="${m.id}" hidden>Ask about this chapter</button></div>
            <p class="tags">${m.tags.map(t => `<span>${esc(t)}</span>`).join('')}</p>
          </div>
        </div></section>`;
    });
    root.innerHTML = h;
  }
  function renderText(m) {
    const sec = $('#m-' + m.id);
    $('.body', sec).innerHTML = fill(m.body);
    const s = ms[m.id];
    $('.stepcap', sec).innerHTML = `<b>${s.step + 1}/${m.steps.length} · ${esc(m.steps[s.step][0])}.</b> ${fill(m.steps[s.step][1])}`;
    $$('[data-step]', sec).forEach(b => b.classList.toggle('on', +b.dataset.step === s.step));
    if (st.math) renderMath(m);
  }
  function renderMath(m) {
    const sec = $('#m-' + m.id);
    $$('.tex[data-tex]', sec).forEach(el => { if (!el.dataset.done) { tex(el, el.dataset.tex, el.classList.contains('disp')); el.dataset.done = '1'; } });
    m.math.forEach((mb, i) => { const el = $(`[data-ex="${m.id}:${i}"]`, sec); try { tex(el, mb.example(plan).replace(/(\d),(?=\d{3})/g, '$1{,}'), true); } catch (e) { el.textContent = ''; } });
  }
  function ctxFor(m, el) {
    return { plan, plan3, st, V, step: ms[m.id].step, sel: ms[m.id].sel, W: Math.max(300, el.clientWidth || 600), go };
  }
  function renderFig(m) {
    const el = $(`[data-fig="${m.id}"]`);
    if (!el || !FIG[m.id]) return;
    try { FIG[m.id].render(el, ctxFor(m, el)); }
    catch (e) { el.innerHTML = `<p class="err">This figure failed to draw (${esc(e.message)}). The text still applies.</p>`; console.error(e); }
  }
  function renderAll() { compute(); renderHero(); renderReadout(); LAB.MODS.forEach(m => { renderText(m); renderFig(m); }); }
  function go(id) { const el = $('#m-' + id); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }

  /* ---------------- hero */
  let heroK = 0, heroTimer = null;
  function renderHero() {
    const p = plan; heroK = Math.min(heroK, p.gridT - 1);
    const cv = $('#herocv');
    FH.paintFrame(cv, p, FH.sliceTime(p, heroK), (g, sc) => {
      FH.gridLines(g, p, 28, 'rgba(255,255,255,0.75)', 0.9, sc);
    });
    $('#herocap').textContent = `slice ${heroK + 1} of ${p.gridT} · ${p.sliceTimes[heroK].toFixed(1)} s · ${p.llmH}×${p.llmW} = ${fmt(p.tokensPerSlice)} tokens, each a 28×28 px square, 2 frames deep`;
    $('#heroslice').max = p.gridT - 1; $('#heroslice').value = heroK;
  }
  function renderReadout() {
    const p = plan;
    $('#ro').innerHTML = [
      ['frames kept', `${fmt(p.nframes)} of ${fmt(p.totalFrames)}`], ['each resized to', `${p.rw}×${p.rh}`], ['slices', `${p.gridT} × ${p.secondPerGrid.toFixed(2)} s`],
      ['tokens per slice', fmt(p.tokensPerSlice)], ['video tokens', fmt(p.videoTokens)], ['KV cache', E.fmtBytes(p.kvBytes)]
    ].map(r => `<div><span>${r[0]}</span><b>${r[1]}</b></div>`).join('');
    $('#mini').textContent = `${p.width}×${p.height} · ${st.duration} s · ${st.fps} fps → ${fmt(p.videoTokens)} video tokens · KV ${E.fmtBytes(p.kvBytes)}`;
    $('#dur-v').textContent = st.duration + ' s';
    $$('#res button').forEach(b => b.classList.toggle('on', +b.dataset.w === st.width));
  }

  /* ---------------- events */
  let raf = 0;
  function schedule() { cancelAnimationFrame(raf); raf = requestAnimationFrame(renderAll); }
  function bind() {
    $('#res').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; st.width = +b.dataset.w; st.height = +b.dataset.h; schedule(); });
    $('#dur').addEventListener('input', e => { st.duration = +e.target.value; schedule(); });
    $('#srcfps').addEventListener('change', e => { st.srcFps = +e.target.value; schedule(); });
    $('#fps').addEventListener('change', e => { st.fps = +e.target.value; schedule(); });
    $('#heroslice').addEventListener('input', e => { heroK = +e.target.value; stopHero(); renderHero(); });
    $('#heroplay').addEventListener('click', () => { heroTimer ? stopHero() : startHero(); });
    $('#mathsw').addEventListener('change', e => { st.math = e.target.checked; $$('.mathbox').forEach(x => { x.hidden = !st.math; }); if (st.math) LAB.MODS.forEach(renderMath); });
    document.addEventListener('click', e => {
      const t = e.target;
      const sb = t.closest('[data-step]');
      if (sb) { stopBuild(); setStep(sb.dataset.mod, +sb.dataset.step); return; }
      const bb = t.closest('[data-build]'); if (bb) { build(bb.dataset.build); return; }
      const ab = t.closest('[data-askabout]'); if (ab) { openAsk(ab.dataset.askabout); return; }
      const lb = t.closest('[data-listen]'); if (lb) { listen(lb.dataset.listen, lb); return; }
      const fg = t.closest('[data-fig]');
      if (fg) {
        const m = LAB.MODS.find(x => x.id === fg.dataset.fig), f = FIG[m.id];
        if (f && f.click) { const c = ctxFor(m, fg); c.ev = e; if (f.click(t, c)) renderFig(m); }
      }
    });
    document.addEventListener('input', e => {
      const fg = e.target.closest('[data-fig]');
      if (fg) { const m = LAB.MODS.find(x => x.id === fg.dataset.fig), f = FIG[m.id]; if (f && f.input && f.input(e.target, ctxFor(m, fg))) { renderFig(m); const el = $(`[data-fig="${m.id}"] input[type=range]`); if (el) el.focus(); } }
    });
    document.addEventListener('keydown', e => {
      if (e.target.closest('input,textarea,select')) return;
      if (e.key === 'Enter' && e.target.closest('[data-go]')) go(e.target.closest('[data-go]').dataset.go);
    });
    const ro = new ResizeObserver(() => { clearTimeout(window.__rz); window.__rz = setTimeout(() => { LAB.MODS.forEach(renderFig); renderHero(); }, 120); });
    ro.observe($('#chapters'));
    // active chapter in nav
    const io = new IntersectionObserver(ents => { ents.forEach(en => { if (en.isIntersecting) { const id = en.target.dataset.id; $$('#chapnav a').forEach(a => a.classList.toggle('on', a.dataset.nav === id)); current = id; } }); }, { rootMargin: '-40% 0px -55% 0px' });
    $$('.mod').forEach(s => io.observe(s));
  }
  let current = 'map';
  function setStep(id, i) { const m = LAB.MODS.find(x => x.id === id); ms[id].step = i; renderText(m); renderFig(m); }
  let buildT = null;
  function build(id) {
    stopBuild();
    const m = LAB.MODS.find(x => x.id === id);
    let i = 0; setStep(id, 0);
    buildT = setInterval(() => { i++; if (i >= m.steps.length) { stopBuild(); return; } setStep(id, i); }, 1900);
  }
  function stopBuild() { if (buildT) { clearInterval(buildT); buildT = null; } }
  function startHero() { $('#heroplay').textContent = 'Pause'; heroTimer = setInterval(() => { heroK = (heroK + 1) % plan.gridT; renderHero(); }, 700); }
  function stopHero() { $('#heroplay').textContent = 'Play slices'; clearInterval(heroTimer); heroTimer = null; }

  /* ---------------- capabilities: Ask (sample), dictation, read-aloud (tts), saved questions (db) */
  let sample = null, dict = null, tts = null, db = null, uid = null;
  const convo = []; // [{role, content}]
  function primer(chId) {
    const m = LAB.MODS.find(x => x.id === chId) || LAB.MODS[0];
    const plain = s => s.replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();
    return `You are the tutor inside an interactive lab page about Qwen2.5-VL-3B (and how Qwen3-VL-4B differs). The learner is a final-year AI student building referring multi-object tracking on Qwen3-VL-4B and studying memory beyond the KV cache. He is a visual, intuition-first learner.
Answer rules: intuition first, then precise detail. Be concise (under 220 words unless asked to go deeper). Every formula must be LaTeX between $...$ (inline) or $$...$$ (display) and must be named. Use the facts below; if something is not in them, say so plainly and label it as your general knowledge or as uncertain. Never invent numbers about Qwen models.
FACTS (from the report arXiv 2502.13923, the released config, qwen-vl-utils 0.0.14, transformers 5.24.1, official QwenLM code):
- Qwen2.5-VL-3B ViT: 32 blocks, width 1280, 16 heads x 80, SwiGLU 1280->3420->1280, RMSNorm, 2D RoPE (theta 1e4), patch 14, temporal patch 2 (two consecutive frames), window attention 112 px (8x8 patches) in all blocks except 7,15,23,31 (full). Attention never crosses temporal slices (cu_seqlens per slice). Patch embed: Conv3d 2x14x14, no bias, 1176 -> 1280.
- Merger: RMSNorm each 1280 vector, concat 2x2 neighbours (5120), Linear 5120->5120, GELU, Linear 5120->2048. One token = 28x28 px x 2 frames.
- Decoder: 36 layers, width 2048, 16 query heads, 2 KV heads (GQA), head 128, q/k/v bias, SwiGLU 2048->11008->2048, RMSNorm eps 1e-6, vocab 151,936, tied input/output embeddings. ~3.09B params decoder, ~0.67B vision+merger, ~3.75B total.
- MRoPE: 64 rotary pairs per head, chunked [16 t, 24 h, 24 w] (t gets the fastest frequencies), rope_theta 1e6. Text: t=h=w. Video: h,w = merged-grid row/col + offset; t = floor(k * (2/sample_fps) * 2) + offset (t counts half-seconds). Official code: next text position = max(t,h,w of video block)+1; transformers 5.24.1 instead advances by max(h,w)/2.
- Video preprocessing: ~2 fps (even frame count, 4..768 frames), frames resized to multiples of 28 with 128..768 tokens of pixels per frame and a total budget 0.9*128000*28^2*2/n; frame indices linspace(0, N-1, n).round().
- KV cache: keys stored after MRoPE rotation; 2*36*2*128*2 bytes = 36,864 B per token in bf16.
- Boxes: absolute pixel coordinates of the resized frame, JSON {"bbox_2d": [...], "label": ...}. Qwen tokenizer: numbers are single-digit tokens.
- Qwen3-VL-4B: SigLIP2-Large ViT (24 layers, width 1024), patch 16 (32x32 px tokens), DeepStack (ViT layers 5,11,17 added after LLM layers 0,1,2), interleaved MRoPE [24,20,20], rope_theta 5e6, text timestamps "<3.0 seconds>" per slice, decoder 36 layers width 2560, 32 q heads / 8 KV heads -> 147,456 B per token, context 262,144.
CURRENT SETTINGS: ${st.width}x${st.height}, ${st.duration}s at ${st.srcFps} fps, sampling ${st.fps} fps -> ${plan.nframes} frames (${plan.sampleFps.toFixed(2)} fps), resized ${plan.rw}x${plan.rh}, ${plan.gridT} slices, ${plan.llmH}x${plan.llmW}=${plan.tokensPerSlice} tokens per slice, ${plan.videoTokens} video tokens, sequence ${plan.seqLen}, KV ${E.fmtBytes(plan.kvBytes)}.
CHAPTER ${m.num} "${m.title}": ${plain(fill(m.body))}`;
  }
  async function initCaps() {
    const C = window.claude;
    if (!C || !C.use) return;
    try { sample = await C.use('sample'); } catch (e) { sample = null; }
    $('#askbtn').hidden = !sample; $$('[data-askabout]').forEach(b => { b.hidden = !sample; });
    if (!sample) $('#noask').hidden = false;
    try { tts = await C.use('tts'); } catch (e) { tts = null; }
    if (tts) $$('[data-listen]').forEach(b => { b.hidden = false; });
    try { dict = await C.use('dictation'); } catch (e) { dict = null; }
    $('#mic').hidden = !dict;
    if (dict) {
      dict.onPartial(({ text }) => { $('#q').dataset.partial = text; $('#q').placeholder = text || 'Ask anything about this chapter'; });
      dict.onFinal(({ text }) => { const q = $('#q'); q.value = (q.value ? q.value + ' ' : '') + text; q.placeholder = 'Ask anything about this chapter'; });
      dict.onState(({ state }) => { $('#mic').classList.toggle('on', state === 'listening'); $('#mic').textContent = state === 'listening' ? 'Stop' : 'Speak'; });
    }
    try {
      db = await C.use('db'); const user = await C.use('user');
      uid = user ? await user.id() : null;
      if (db && uid) loadSaved();
    } catch (e) { db = null; }
  }
  function savedCol() { return db.collection('data/users/' + uid); }
  async function loadSaved() {
    const box = $('#saved'), timer = setTimeout(() => { box.textContent = 'Saved questions are taking long to load.'; }, 10000);
    try {
      const snap = await savedCol().orderBy('at', 'desc').limit(30).get();
      clearTimeout(timer);
      const rows = (snap.docs || snap).map(d => (d.data ? d.data() : d));
      box.innerHTML = rows.length ? rows.map(r => `<details><summary>${esc(String(r.chapter || ''))} · ${esc(String(r.q || '').slice(0, 90))}</summary><div class="ans rich" data-raw="${esc(String(r.a || ''))}"></div></details>`).join('') : '<p class="cap">No saved questions yet. Every question you ask is saved here.</p>';
      $$('.ans.rich', box).forEach(el => rich(el, el.dataset.raw));
    } catch (e) { clearTimeout(timer); box.innerHTML = '<p class="cap">Saved questions are unavailable right now.</p>'; }
  }
  async function saveQA(chapter, q, a) {
    if (!db || !uid) return;
    try { await savedCol().doc('q' + Date.now()).set({ chapter, q, a: a.slice(0, 8000), at: Date.now() }); } catch (e) { /* not saved */ }
  }
  let askCh = 'map', abort = null, convoCh = null;
  function openAsk(ch) {
    askCh = ch || current;
    const m = LAB.MODS.find(x => x.id === askCh);
    $('#askch').textContent = `${m.num} · ${m.title}`;
    $('#askpanel').hidden = false; $('#askpanel').classList.add('open');
    setTimeout(() => $('#q').focus(), 50);
  }
  function closeAsk() { $('#askpanel').classList.remove('open'); $('#askpanel').hidden = true; }
  async function ask() {
    const q = $('#q').value.trim();
    const err = $('#askerr');
    if (!q) { err.textContent = 'Type or speak a question first.'; return; }
    err.textContent = '';
    if (!sample) { err.textContent = 'Asking Claude is not available in this view.'; return; }
    if (abort) abort.abort();
    abort = new AbortController();
    const first = convo.length === 0;
    let content = q;
    if (first) { content = primer(askCh) + '\n\nQUESTION: ' + q; convoCh = askCh; }
    else if (askCh !== convoCh) { const m2 = LAB.MODS.find(x => x.id === askCh); content = `The learner moved to chapter ${m2.num} "${m2.title}": ${fill(m2.body).replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim()}\n\nQUESTION: ${q}`; convoCh = askCh; }
    convo.push({ role: 'user', content });
    const thread = $('#thread');
    const qa = document.createElement('div'); qa.className = 'qa1';
    qa.innerHTML = `<p class="uq"></p><div class="ans rich"><span class="cap">Thinking…</span></div><div class="ansact"><button class="lis" hidden>Listen</button></div>`;
    $('.uq', qa).textContent = q;
    thread.appendChild(qa); qa.scrollIntoView({ block: 'end' });
    $('#q').value = '';
    const ansEl = $('.ans', qa);
    $('#send').disabled = true;
    try {
      const res = await sample(convo.slice(), { signal: abort.signal, cache: false, onText: ({ text }) => { ansEl.textContent = text; } });
      const text = res.text || '';
      convo.push({ role: 'assistant', content: text });
      rich(ansEl, text);
      if (tts) { const lb = $('.lis', qa); lb.hidden = false; lb.onclick = () => speak([plainMath(text)], lb); }
      saveQA($('#askch').textContent, q, text);
    } catch (e) {
      convo.pop();
      const code = e && e.code;
      ansEl.innerHTML = '';
      const p = document.createElement('p'); p.className = 'err';
      p.textContent = code === 'not_granted' ? 'Claude access was not granted for this page.' : code === 'rate_limited' ? 'Too many questions at once. Wait a minute, then ask again.' : (e && e.name === 'AbortError') ? 'Stopped.' : 'That question could not be answered right now.';
      ansEl.appendChild(p);
      if (code === 'not_granted') { $('#askbtn').hidden = true; }
    } finally { $('#send').disabled = false; }
  }
  /* minimal markdown + KaTeX: $$..$$, $..$, **bold**, `code`, paragraphs, - bullets. Text set as text, never markup. */
  function rich(el, text) {
    el.innerHTML = '';
    const blocks = String(text).split(/\n{2,}/);
    blocks.forEach(b => {
      const lines = b.split('\n');
      const isList = lines.every(l => /^\s*([-*]|\d+\.)\s+/.test(l) || !l.trim());
      if (isList) { const ul = document.createElement('ul'); lines.filter(l => l.trim()).forEach(l => { const li = document.createElement('li'); inline(li, l.replace(/^\s*([-*]|\d+\.)\s+/, '')); ul.appendChild(li); }); el.appendChild(ul); }
      else { const p = document.createElement('p'); inline(p, b); el.appendChild(p); }
    });
  }
  function inline(el, s) {
    const parts = s.split(/(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|\*\*[^*]+\*\*|`[^`]+`)/g);
    parts.forEach(pt => {
      if (!pt) return;
      if (pt.startsWith('$$')) { const d = document.createElement('div'); d.className = 'tex disp'; tex(d, pt.slice(2, -2), true); el.appendChild(d); }
      else if (pt.startsWith('$') && pt.length > 2) { const sp = document.createElement('span'); tex(sp, pt.slice(1, -1), false); el.appendChild(sp); }
      else if (pt.startsWith('**')) { const b = document.createElement('b'); b.textContent = pt.slice(2, -2); el.appendChild(b); }
      else if (pt.startsWith('`')) { const c = document.createElement('code'); c.textContent = pt.slice(1, -1); el.appendChild(c); }
      else el.appendChild(document.createTextNode(pt));
    });
  }
  const plainMath = s => String(s).replace(/\$\$?([^$]+)\$\$?/g, ' (formula) ').replace(/[*`#]/g, '').slice(0, 1990);
  async function speak(lines, btn) {
    if (!tts) return;
    try {
      if (btn) btn.textContent = 'Stop';
      if (btn && btn.dataset.playing === '1') { tts.stop(); return; }
      if (btn) btn.dataset.playing = '1';
      await tts.speak(lines.map(t => ({ text: t.slice(0, 1990) })));
    } catch (e) { /* stopped or unavailable */ }
    finally { if (btn) { btn.textContent = 'Listen'; btn.dataset.playing = '0'; } }
  }
  function listen(id, btn) {
    const m = LAB.MODS.find(x => x.id === id);
    const plain = s => s.replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();
    const paras = fill(m.body).split(/<\/p>/).map(plain).filter(Boolean);
    speak([m.say].concat(paras), btn);
  }
  function bindAsk() {
    $('#askbtn').addEventListener('click', () => openAsk(current));
    $('#askclose').addEventListener('click', closeAsk);
    $('#send').addEventListener('click', ask);
    $('#q').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(); } });
    $('#q').addEventListener('input', () => { $('#askerr').textContent = ''; });
    $('#newq').addEventListener('click', () => { convo.length = 0; $('#thread').innerHTML = ''; });
    $('#mic').addEventListener('click', () => {
      if (!dict) return;
      if ($('#mic').classList.contains('on')) { dict.stop().catch(() => {}); return; }
      dict.start().catch(e => { if (e && e.code === 'not_granted') $('#mic').hidden = true; });
    });
    $('#savedtgl').addEventListener('click', () => { const s = $('#saved'); s.hidden = !s.hidden; if (!s.hidden && db && uid) loadSaved(); });
  }

  /* ---------------- start */
  function start() {
    buildNav(); buildChapters(); compute(); bind(); bindAsk(); renderAll();
    $('#dur').value = st.duration;
    if (location.hash && location.hash.startsWith('#m-')) { const el = $(location.hash); if (el) setTimeout(() => el.scrollIntoView(), 60); }
    initCaps();
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) startHero();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
}
