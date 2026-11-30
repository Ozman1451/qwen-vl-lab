/* Figures: one renderer per chapter. Each gets (el, ctx) and redraws from the live plan.
   ctx = { plan, plan3, st, step, sel, W, V, E, S }.  Values shown are from the engine (real arithmetic)
   unless a figure says ILLUSTRATIVE. */
(function (root) {
  'use strict';
  const FIG = {};
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = n => Math.round(n).toLocaleString('en-US');
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const svgOpen = (w, h, label, cls) => `<svg class="${cls || 'fg'}" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${esc(label)}" style="max-width:100%;height:auto">` +
    `<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M1 1L9 5L1 9" fill="none" stroke="currentColor" stroke-width="1.6"/></marker></defs>`;
  const box = (x, y, w, h, cls, rx) => `<rect class="${cls || 'n'}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx == null ? 6 : rx}"/>`;
  const txt = (x, y, s, cls, anchor) => `<text class="${cls || 'lb'}" x="${x}" y="${y}" text-anchor="${anchor || 'middle'}">${esc(s)}</text>`;
  const arrow = (x1, y1, x2, y2, cls) => `<line class="${cls || 'ar'}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" marker-end="url(#ah)"/>`;
  const on = (cond) => cond ? ' on' : '';

  /* draw a scene frame for slice k into a canvas element, sized to its CSS box */
  function paintFrame(cv, plan, tSec, overlayFn) {
    const S = root.Scene;
    const dpr = Math.min(2, root.devicePixelRatio || 1);
    const cw = cv.clientWidth || 320, ch = Math.round(cw * plan.rh / plan.rw);
    cv.style.height = ch + 'px';
    cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
    const g = cv.getContext('2d');
    const src = S.canvasAt(plan.rw, plan.rh, tSec);
    g.imageSmoothingEnabled = true;
    g.drawImage(src, 0, 0, cv.width, cv.height);
    if (overlayFn) { g.save(); g.scale(cv.width / plan.rw, cv.height / plan.rh); overlayFn(g, cv.width / plan.rw); g.restore(); }
  }
  const sliceTime = (plan, k) => plan.frameIdx[2 * k] / plan.srcFps;

  function gridLines(g, plan, step, color, lw, scale) {
    g.strokeStyle = color; g.lineWidth = lw / scale;
    g.beginPath();
    for (let x = step; x < plan.rw; x += step) { g.moveTo(x, 0); g.lineTo(x, plan.rh); }
    for (let y = step; y < plan.rh; y += step) { g.moveTo(0, y); g.lineTo(plan.rw, y); }
    g.stroke();
  }
  /* resolve a CSS colour variable to rgb() (canvas cannot parse light-dark()) */
  function css(name) {
    let probe = document.getElementById('__cprobe');
    if (!probe) { probe = document.createElement('span'); probe.id = '__cprobe'; probe.style.display = 'none'; document.body.appendChild(probe); }
    probe.style.color = `var(${name})`;
    return getComputedStyle(probe).color || '#2456E0';
  }

  /* ============================================================ 01 map */
  FIG.map = {
    render(el, c) {
      const p = c.plan, V = c.V;
      const st = [
        ['patches', 'Video file', `${V.W}×${V.H} · ${V.srcFps} fps · ${V.dur} s`, `${V.total} frames × ${V.H}×${V.W}×3`],
        ['patches', 'Frame sampler', `keeps ${V.n} frames · ${V.sfps} fps · resize`, `${V.n} frames × ${V.rh}×${V.rw}×3`],
        ['patches', 'Patch cutter', '2 frames × 14×14 px per brick', `${V.patches} bricks × 1,176 numbers`],
        ['vit', 'Vision encoder ×32', 'window attention + 4 full blocks', `${V.patches} vectors × 1,280`],
        ['merger', 'Merger 2×2 → 1', 'MLP 5,120 → 2,048', `${V.vtok} video tokens × 2,048`],
        ['splice', 'Splice with text', 'chat template + (t, h, w) positions', `${V.seq} vectors × 2,048`],
        ['layer', 'Decoder ×36', 'attention + MLP per layer', 'last vector × 2,048'],
        ['output', 'Output head', 'scores 151,936 tokens', 'one token → appended → loop']
      ];
      let h = '<ol class="route">';
      st.forEach((s, i) => {
        h += `<li class="st${on(c.step === i)}" data-go="${s[0]}" tabindex="0"><span class="sn">${i + 1}</span><span class="sx"><b>${esc(s[1])}</b><span>${esc(s[2])}</span></span></li>`;
        if (i === 6) h += `<li class="kvside${on(c.step === 6)}" data-go="kv"><b>KV cache</b><span>36 layers × K,V × ${esc(V.seq)} tokens × 2 heads × 128 = <b>${esc(V.kv)}</b></span></li>`;
        h += `<li class="ed${on(c.step === i)}"><span>${esc(s[3])}</span></li>`;
      });
      h += '</ol>';
      el.innerHTML = h;
    },
    click(t, c) { const li = t.closest('[data-go]'); if (li) { c.go(li.dataset.go); } return false; }
  };

  /* ============================================================ 02 patches */
  FIG.patches = {
    render(el, c) {
      const p = c.plan, s = c.sel, W = Math.min(c.W, 720);
      s.k = clamp(s.k == null ? Math.min(2, p.gridT - 1) : s.k, 0, p.gridT - 1);
      if (s.pr == null) { const car = root.Scene.OBJECTS[0]; const b = root.Scene.boxAt(car, sliceTime(p, s.k)); s.pr = Math.floor((b[1] + 18) * p.rh / 360 / 14); s.pc = Math.floor((b[0] + 50) * p.rw / 640 / 14); }
      s.pr = clamp(s.pr, 0, p.gridH - 1); s.pc = clamp(s.pc, 0, p.gridW - 1);
      // timeline
      const th = 96, x0 = 14, x1 = W - 14, dur = p.totalFrames / p.srcFps;
      const X = sec => x0 + (x1 - x0) * sec / dur;
      let t = svgOpen(W, th, 'Timeline: source frames, sampled frames and pairs');
      t += `<line class="ax" x1="${x0}" y1="30" x2="${x1}" y2="30"/>`;
      const dense = p.totalFrames > (x1 - x0) / 2;
      if (dense) t += `<rect class="srcband" x="${x0}" y="22" width="${x1 - x0}" height="8"/>`;
      else for (let i = 0; i < p.totalFrames; i++) t += `<line class="srcf" x1="${X(i / p.srcFps)}" y1="22" x2="${X(i / p.srcFps)}" y2="30"/>`;
      t += txt(x0, 14, `${fmt(p.totalFrames)} source frames`, 'sm', 'start');
      t += txt(x1, 14, `${dur.toFixed(1)} s`, 'sm', 'end');
      if (c.step >= 0) p.frameIdx.forEach(fi => { t += `<line class="samp" x1="${X(fi / p.srcFps)}" y1="30" x2="${X(fi / p.srcFps)}" y2="46"/>`; });
      if (c.step >= 1) {
        for (let k = 0; k < p.gridT; k++) {
          const a = X(p.frameIdx[2 * k] / p.srcFps), b = X(p.frameIdx[2 * k + 1] / p.srcFps), sel = k === s.k;
          t += `<path class="br${sel ? ' on' : ''}" d="M${a} 52 V58 H${Math.max(b, a + 2)} V52" data-k="${k}"/>`;
          t += `<rect class="hit" x="${a - 3}" y="44" width="${Math.max(b - a, 2) + 6}" height="30" data-k="${k}"/>`;
          if (p.gridT <= 24 || sel) t += `<text class="sm${sel ? ' acc' : ''}" x="${(a + b) / 2}" y="72" text-anchor="middle" data-k="${k}">${k}</text>`;
        }
        t += txt(x0, 90, `${p.nframes} sampled frames → ${p.gridT} slices of ${p.secondPerGrid.toFixed(2)} s (tap a slice)`, 'sm', 'start');
      }
      t += '</svg>';
      // frame + brick
      const ps = (p.gridH * p.gridW);
      let f = `<div class="frame"><canvas class="cv"></canvas><span class="dim">${c.step >= 2 ? `${p.rw}×${p.rh} (was ${p.width}×${p.height})` : `slice ${s.k} · ${sliceTime(p, s.k).toFixed(2)} s`}</span></div>`;
      let b = '';
      if (c.step >= 3) {
        b = `<div class="brick"><div class="crops"><canvas class="crop" data-f="0"></canvas><canvas class="crop" data-f="1"></canvas></div>
        <div class="bflow"><span>brick (${s.pr}, ${s.pc}) of ${fmt(ps)}: 2 frames × 14×14 px × 3 colours</span>
        <span class="arrowtxt">unroll → <b>1,176</b> numbers</span>
        <span class="arrowtxt${on(c.step >= 4)}">× W<sub>pe</sub> (1,280 × 1,176) → <b>1,280</b> numbers</span>
        <span class="vecbar"><i style="width:${c.step >= 4 ? 100 : 92}%"></i></span></div></div>`;
      }
      el.innerHTML = t + f + b;
      const cv = el.querySelector('.cv');
      const acc = css('--acc');
      paintFrame(cv, p, sliceTime(p, s.k), (g, sc) => {
        if (c.step >= 3) {
          gridLines(g, p, 14, 'rgba(255,255,255,0.55)', 0.6, sc);
          g.strokeStyle = acc; g.lineWidth = 2.5 / sc; g.strokeRect(s.pc * 14, s.pr * 14, 14, 14);
        } else if (c.step === 2) {
          gridLines(g, p, 28, 'rgba(255,255,255,0.35)', 0.6, sc);
        }
      });
      if (c.step >= 3) {
        el.querySelectorAll('.crop').forEach(cc => {
          const fi = p.frameIdx[2 * s.k + (+cc.dataset.f)];
          const src = root.Scene.canvasAt(p.rw, p.rh, fi / p.srcFps);
          cc.width = 14; cc.height = 14;
          const g = cc.getContext('2d'); g.imageSmoothingEnabled = false;
          g.drawImage(src, s.pc * 14, s.pr * 14, 14, 14, 0, 0, 14, 14);
        });
      }
    },
    click(t, c) {
      if (t.dataset.k != null) { c.sel.k = +t.dataset.k; return true; }
      if (t.classList.contains('cv') && c.step >= 3) {
        const r = t.getBoundingClientRect(), p = c.plan;
        c.sel.pc = Math.floor((c.ev.clientX - r.left) / r.width * p.gridW);
        c.sel.pr = Math.floor((c.ev.clientY - r.top) / r.height * p.gridH);
        return true;
      }
      return false;
    }
  };

  /* ============================================================ 03 vit */
  FIG.vit = {
    render(el, c) {
      const p = c.plan, s = c.sel, E = root.Engine;
      s.k = clamp(s.k == null ? Math.min(2, p.gridT - 1) : s.k, 0, p.gridT - 1);
      if (c.step === 2 && s.layerFromStep !== 2) { s.layer = 0; s.layerFromStep = 2; }
      if (c.step === 3 && s.layerFromStep !== 3) { s.layer = 7; s.layerFromStep = 3; }
      s.layer = s.layer == null ? 0 : s.layer;
      if (s.pr == null) { const b = root.Scene.boxAt(root.Scene.OBJECTS[0], sliceTime(p, s.k)); s.pr = Math.floor((b[1] + 20) * p.rh / 360 / 14); s.pc = Math.floor((b[0] + 60) * p.rw / 640 / 14); }
      s.pr = clamp(s.pr, 0, p.gridH - 1); s.pc = clamp(s.pc, 0, p.gridW - 1);
      const full = [7, 15, 23, 31].includes(s.layer);
      // layer strip
      let ls = '<div class="layers" role="group" aria-label="Vision blocks">';
      for (let i = 0; i < 32; i++) ls += `<button class="lc${[7, 15, 23, 31].includes(i) ? ' full' : ''}${i === s.layer ? ' on' : ''}" data-layer="${i}" aria-label="block ${i}">${i}</button>`;
      ls += `</div><p class="cap">Block <b>${s.layer}</b>: ${full ? 'full attention across the slice' : 'window attention (8×8 bricks)'} · tap a brick to see what it can attend to</p>`;
      const cost = E.vitCost(p);
      const fr = `<div class="frame"><canvas class="cv"></canvas><span class="dim">slice ${s.k} · ${p.gridH}×${p.gridW} bricks · ${cost.windows} windows</span></div>`;
      // other slices
      let th = '<div class="thumbs">';
      const ks = [...new Set([0, Math.floor(p.gridT / 2), p.gridT - 1, s.k])].sort((a, b) => a - b).slice(0, 4);
      ks.forEach(k => { th += `<figure class="th${k === s.k ? ' on' : ''}" data-k="${k}"><canvas class="tcv" data-k="${k}"></canvas><figcaption>${k === s.k ? 'this slice' : 'slice ' + k + ': never attended'}</figcaption></figure>`; });
      th += '</div>';
      const bars = `<div class="meter"><div class="mrow"><span>full attention</span><span class="mbar"><i style="width:100%"></i></span><span class="mv">${fmt(cost.fullPairs)} pairs</span></div>
        <div class="mrow"><span>windowed</span><span class="mbar"><i class="acc" style="width:${Math.max(0.6, 100 * cost.windowPairs / cost.fullPairs).toFixed(1)}%"></i></span><span class="mv">${fmt(cost.windowPairs)} pairs</span></div></div>`;
      // block anatomy
      const W = Math.min(c.W, 520), bh = 132, bw = Math.min(118, (W - 60) / 4);
      let a = svgOpen(W, bh, 'One vision block: RMSNorm, attention, add, RMSNorm, SwiGLU MLP, add');
      const xs = [10, 10 + (bw + 14), 10 + 2 * (bw + 14), 10 + 3 * (bw + 14)];
      const lab = [['RMSNorm', ''], ['Attention', '16 heads × 80'], ['RMSNorm', ''], ['SwiGLU MLP', '1,280→3,420→1,280']];
      a += `<line class="bus" x1="4" y1="22" x2="${W - 4}" y2="22"/>` + txt(W - 6, 14, 'brick vector (1,280)', 'sm', 'end');
      lab.forEach((l, i) => {
        a += box(xs[i], 44, bw, 46, 'n' + on((c.step === 1) && (i === 1 || i === 3)));
        a += txt(xs[i] + bw / 2, 66, l[0], 'lb');
        if (l[1]) a += txt(xs[i] + bw / 2, 82, l[1], 'sm');
      });
      a += arrow(xs[0] + bw, 67, xs[1] - 2, 67) + arrow(xs[2] + bw, 67, xs[3] - 2, 67);
      a += `<path class="ar" d="M${xs[1] + bw / 2} 44 V26" marker-end="url(#ah)"/><path class="ar" d="M${xs[3] + bw / 2} 44 V26" marker-end="url(#ah)"/>`;
      a += txt(xs[1] + bw / 2 + 4, 38, '+', 'lb', 'start') + txt(xs[3] + bw / 2 + 4, 38, '+', 'lb', 'start');
      a += txt(W / 2, 118, '× 32 blocks · positions: 2D RoPE (row, column)', 'sm');
      a += '</svg>';
      el.innerHTML = ls + fr + bars + (c.step >= 4 ? th : '') + (c.step <= 1 ? a : '');
      const acc = css('--acc');
      const ws = E.windows(p);
      paintFrame(el.querySelector('.cv'), p, sliceTime(p, s.k), (g, sc) => {
        gridLines(g, p, 14, 'rgba(255,255,255,0.35)', 0.5, sc);
        if (c.step >= 2 || c.step === 0) {
          ws.forEach((w, i) => {
            g.fillStyle = ((w.r / 4 + w.c / 4) % 2) ? 'rgba(36,86,224,0.10)' : 'rgba(255,255,255,0.10)';
            g.fillRect(w.c * 28, w.r * 28, w.w * 28, w.h * 28);
            g.strokeStyle = 'rgba(255,255,255,0.9)'; g.lineWidth = 1.5 / sc; g.strokeRect(w.c * 28, w.r * 28, w.w * 28, w.h * 28);
          });
        }
        // scope of the selected brick
        const mr = Math.floor(s.pr / 2), mc = Math.floor(s.pc / 2);
        if (c.step >= 2) {
          let x, y, ww, hh;
          if (full) { x = 0; y = 0; ww = p.rw; hh = p.rh; }
          else { const w = ws.find(w => mr >= w.r && mr < w.r + w.h && mc >= w.c && mc < w.c + w.w); x = w.c * 28; y = w.r * 28; ww = w.w * 28; hh = w.h * 28; }
          g.fillStyle = 'rgba(0,0,0,0.42)';
          g.beginPath(); g.rect(0, 0, p.rw, p.rh); g.rect(x, y, ww, hh); g.fill('evenodd');
          g.strokeStyle = acc; g.lineWidth = 3 / sc; g.strokeRect(x, y, ww, hh);
        }
        g.fillStyle = acc; g.fillRect(s.pc * 14, s.pr * 14, 14, 14);
      });
      if (c.step >= 4) el.querySelectorAll('.tcv').forEach(cv => {
        const k = +cv.dataset.k;
        paintFrame(cv, p, sliceTime(p, k), (g) => { if (k !== s.k) { g.fillStyle = 'rgba(0,0,0,0.55)'; g.fillRect(0, 0, p.rw, p.rh); } });
      });
    },
    click(t, c) {
      if (t.dataset.layer != null) { c.sel.layer = +t.dataset.layer; return true; }
      const th = t.closest('[data-k]'); if (th && th.dataset.k != null && !t.classList.contains('cv')) { c.sel.k = +th.dataset.k; return true; }
      if (t.classList.contains('cv')) {
        const r = t.getBoundingClientRect(), p = c.plan;
        c.sel.pc = Math.floor((c.ev.clientX - r.left) / r.width * p.gridW);
        c.sel.pr = Math.floor((c.ev.clientY - r.top) / r.height * p.gridH);
        return true;
      }
      return false;
    }
  };

  /* ============================================================ 04 merger */
  FIG.merger = {
    render(el, c) {
      const p = c.plan, s = c.sel;
      s.k = clamp(s.k == null ? Math.min(2, p.gridT - 1) : s.k, 0, p.gridT - 1);
      if (s.mr == null) { const b = root.Scene.boxAt(root.Scene.OBJECTS[0], sliceTime(p, s.k)); s.mr = Math.floor((b[1] + 18) * p.rh / 360 / 28); s.mc = Math.floor((b[0] + 40) * p.rw / 640 / 28); }
      s.mr = clamp(s.mr, 0, p.llmH - 1); s.mc = clamp(s.mc, 0, p.llmW - 1);
      const fr = `<div class="frame"><canvas class="cv"></canvas><span class="dim">${c.step >= 3 ? `${p.llmH}×${p.llmW} tokens per slice` : `group (${s.mr}, ${s.mc}) · tap another`}</span></div>`;
      // flow diagram (horizontal when there is room, vertical on a phone)
      const W = Math.min(c.W, 600);
      let d;
      if (W >= 500) {
        const H = 140;
        d = svgOpen(W, H, 'Four 1,280-vectors concatenated to 5,120, MLP to one 2,048 token');
        const x0 = 8, bw = 74;
        for (let i = 0; i < 4; i++) d += `<rect class="vb${on(c.step === 0 || c.step === 1)}" x="${x0}" y="${14 + i * 18}" width="${bw}" height="12" rx="2"/>`;
        d += txt(x0 + bw / 2, 100, '4 × 1,280', 'sm');
        const cx = x0 + bw + 26, cw = 96;
        d += arrow(x0 + bw + 4, 50, cx - 4, 50);
        d += `<rect class="vb${on(c.step === 1)}" x="${cx}" y="40" width="${cw}" height="18" rx="2"/>` + txt(cx + cw / 2, 78, 'concat 5,120', 'sm');
        const mx = cx + cw + 22, mw = 150;
        d += arrow(cx + cw + 4, 50, mx - 4, 50);
        d += box(mx, 26, mw, 48, 'n' + on(c.step === 2)) + txt(mx + mw / 2, 46, 'MLP', 'lb') + txt(mx + mw / 2, 64, '5,120→5,120→2,048', 'sm');
        const tx = mx + mw + 20, tw = Math.max(40, W - tx - 8);
        d += arrow(mx + mw + 4, 50, tx - 4, 50);
        d += `<rect class="tok${on(c.step >= 2)}" x="${tx}" y="38" width="${tw}" height="22" rx="3"/>` + txt(tx + tw / 2, 78, '1 token (2,048)', 'sm');
        d += txt(W / 2, 128, 'one token = 28×28 px × 2 frames', 'sm');
      } else {
        const H = 236, bw = W - 150;
        d = svgOpen(W, H, 'Four 1,280-vectors concatenated to 5,120, MLP to one 2,048 token');
        for (let i = 0; i < 4; i++) d += `<rect class="vb${on(c.step === 0 || c.step === 1)}" x="8" y="${8 + i * 14}" width="${bw * 0.25}" height="10" rx="2"/>`;
        d += txt(bw * 0.25 + 18, 36, '4 × 1,280 bricks', 'sm', 'start');
        d += arrow(8 + bw * 0.12, 66, 8 + bw * 0.12, 80);
        d += `<rect class="vb${on(c.step === 1)}" x="8" y="84" width="${bw}" height="16" rx="2"/>` + txt(bw + 18, 97, 'concat 5,120', 'sm', 'start');
        d += arrow(8 + bw / 2, 102, 8 + bw / 2, 116);
        d += box(8, 120, bw, 48, 'n' + on(c.step === 2)) + txt(8 + bw / 2, 140, 'MLP', 'lb') + txt(8 + bw / 2, 158, '5,120→5,120→2,048', 'sm');
        d += arrow(8 + bw / 2, 170, 8 + bw / 2, 184);
        d += `<rect class="tok${on(c.step >= 2)}" x="8" y="188" width="${bw * 0.4}" height="20" rx="3"/>` + txt(bw * 0.4 + 18, 203, '1 token (2,048)', 'sm', 'start');
        d += txt(8, 228, 'one token = 28×28 px × 2 frames', 'sm', 'start');
      }
      d += '</svg>';
      // funnel
      const rawN = p.totalFrames * p.width * p.height * 3, smp = p.nframes * p.rw * p.rh * 3, vit = p.patches * 1280, tok = p.videoTokens * 2048, kv = p.videoTokens * 18432;
      const rows = [['raw video', rawN], ['sampled + resized', smp], ['bricks (same numbers)', p.patches * 1176], ['vision vectors', vit], ['video tokens', tok], ['their KV cache (36 layers)', kv]];
      const lmax = Math.log10(Math.max(...rows.map(r => r[1])));
      let fn = '<div class="funnel">';
      rows.forEach((r, i) => {
        const w = 8 + 92 * (Math.log10(r[1]) - 5) / Math.max(0.1, lmax - 5);
        fn += `<div class="frow${on(c.step === 4 && (i === 4 || i === 5))}${i === 5 ? ' mem' : ''}"><span>${r[0]}</span><span class="fbar"><i style="width:${clamp(w, 4, 100).toFixed(1)}%"></i></span><span class="fv">${fmtBig(r[1])}</span></div>`;
      });
      fn += '<p class="cap">numbers kept at each stage (log scale)</p></div>';
      el.innerHTML = fr + d + (c.step >= 3 ? fn : '');
      const acc = css('--acc');
      paintFrame(el.querySelector('.cv'), p, sliceTime(p, s.k), (g, sc) => {
        gridLines(g, p, 14, 'rgba(255,255,255,0.28)', 0.5, sc);
        gridLines(g, p, 28, 'rgba(255,255,255,0.85)', 1.1, sc);
        g.strokeStyle = acc; g.lineWidth = 3 / sc; g.strokeRect(s.mc * 28, s.mr * 28, 28, 28);
        g.fillStyle = 'rgba(36,86,224,0.25)'; g.fillRect(s.mc * 28, s.mr * 28, 28, 28);
      });
    },
    click(t, c) {
      if (t.classList.contains('cv')) {
        const r = t.getBoundingClientRect(), p = c.plan;
        c.sel.mc = Math.floor((c.ev.clientX - r.left) / r.width * p.llmW);
        c.sel.mr = Math.floor((c.ev.clientY - r.top) / r.height * p.llmH);
        return true;
      }
      return false;
    }
  };
  function fmtBig(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + ' B';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + ' M';
    if (n >= 1e3) return (n / 1e3).toFixed(0) + ' k';
    return String(n);
  }

  /* ============================================================ 05 splice */
  const SYS = ['<|im_start|>', 'system', '\\n', 'You', ' are', ' a', ' helpful', ' assistant', '.', '<|im_end|>', '\\n', '<|im_start|>', 'user', '\\n'];
  const ASST = ['<|im_end|>', '\\n', '<|im_start|>', 'assistant', '\\n'];
  const SPECIAL_IDS = { '<|im_start|>': 151644, '<|im_end|>': 151645, '<|vision_start|>': 151652, '<|vision_end|>': 151653, '<|video_pad|>': 151656 };
  function qTokens(q) { return q.match(/\s?[A-Za-z]+|\s?\d|[^\sA-Za-z\d]/g) || []; }
  FIG.splice = {
    render(el, c) {
      const p = c.plan, s = c.sel, q = qTokens(c.st.question);
      s.pick = s.pick || { kind: 'video', j: Math.floor(p.tokensPerSlice * 2.5) % p.videoTokens };
      const chip = (tok, kind, attrs) => `<button class="tk ${kind}${s.pick.tok === tok && s.pick.kind === kind && !attrs ? ' on' : ''}" ${attrs || `data-tok="${esc(tok)}" data-kind="${kind}"`}>${esc(tok.replace(/^ /, '·'))}</button>`;
      let h = '<div class="strip">';
      SYS.forEach(t => { h += chip(t, SPECIAL_IDS[t] ? 'sp' : 'tx'); });
      h += chip('<|vision_start|>', 'sp');
      if (c.step === 0) {
        h += chip('<|video_pad|>', 'sp');
      } else {
        const show = p.gridT <= 6 ? [...Array(p.gridT).keys()] : [0, 1, 2, -1, p.gridT - 2, p.gridT - 1];
        show.forEach(k => {
          if (k === -1) { h += `<span class="more">… ${p.gridT - 5} more slices …</span>`; return; }
          const cells = Math.min(p.tokensPerSlice, 400);
          let g = `<span class="vs" style="--cols:${p.llmW}">`;
          for (let i = 0; i < cells; i++) {
            const j = k * p.tokensPerSlice + i;
            g += `<i class="${s.pick.kind === 'video' && s.pick.j === j ? 'on' : ''}" data-j="${j}"></i>`;
          }
          g += `</span>`;
          h += `<span class="vslice${c.step >= 3 ? ' filled' : ''}"><span class="vt">slice ${k} · ${p.tokensPerSlice} tokens</span>${g}</span>`;
        });
      }
      h += chip('<|vision_end|>', 'sp');
      q.forEach(t => { h += chip(t, 'tx'); });
      ASST.forEach(t => { h += chip(t, SPECIAL_IDS[t] ? 'sp' : 'tx'); });
      h += '</div>';
      // info panel
      let info;
      if (s.pick.kind === 'video') {
        const pos = root.Engine.videoTokenPos(p, s.pick.j);
        info = `<div class="info"><b>Video token #${fmt(s.pick.j)}</b> · sequence index ${fmt(p.start + s.pick.j)} · MRoPE (t, h, w) = (${pos.t}, ${pos.h}, ${pos.w})<br>slice ${pos.slice}, row ${pos.row}, column ${pos.col} of the merged grid<br>vector: <b>merger output #${fmt(s.pick.j)}</b>, written over the <code>&lt;|video_pad|&gt;</code> row${c.step >= 3 ? '' : ' (after the scatter step)'}<br>covers pixels x ${pos.col * 28}–${pos.col * 28 + 27}, y ${pos.row * 28}–${pos.row * 28 + 27} of frames ${2 * pos.slice} and ${2 * pos.slice + 1}</div>`;
      } else {
        const id = SPECIAL_IDS[s.pick.tok];
        info = `<div class="info"><b>${esc(s.pick.tok)}</b> · ${id ? `special token, id <b>${id}</b>` : 'text token (id from the tokenizer; not loaded here)'}<br>vector: <b>row ${id ? id : 'id'} of the embedding table</b> E (151,936 × 2,048), a fixed weight</div>`;
      }
      const W = Math.min(c.W, 520);
      let e = svgOpen(W, 96, 'Embedding table with one row highlighted');
      e += `<rect class="n" x="10" y="10" width="${W * 0.42}" height="76" rx="3"/>`;
      for (let i = 0; i < 18; i++) e += `<line class="rowl" x1="12" y1="${14 + i * 4}" x2="${10 + W * 0.42 - 2}" y2="${14 + i * 4}"/>`;
      const hi = s.pick.kind === 'video' ? -1 : 6;
      if (hi >= 0) e += `<rect class="hirow" x="12" y="${12 + hi * 4}" width="${W * 0.42 - 4}" height="4"/>`;
      e += txt(10 + W * 0.21, 100 - 2, 'E: 151,936 × 2,048', 'sm');
      const mx = W * 0.52;
      e += `<rect class="${s.pick.kind === 'video' ? 'tok on' : 'n'}" x="${mx}" y="34" width="${W * 0.44}" height="22" rx="3"/>`;
      e += txt(mx + W * 0.22, 26, s.pick.kind === 'video' ? 'merger output (2,048)' : 'looked-up row (2,048)', 'sm');
      e += arrow(10 + W * 0.42 + 4, 45, mx - 4, 45, hi >= 0 ? 'ar on' : 'ar dimar');
      e += '</svg>';
      el.innerHTML = h + `<p class="cap">${c.step === 0 ? 'one placeholder before expansion' : `${fmt(p.videoTokens)} video positions · sequence length ${fmt(p.seqLen)} · tap a token`}</p>` + info + e;
    },
    click(t, c) {
      if (t.dataset.j != null) { c.sel.pick = { kind: 'video', j: +t.dataset.j }; return true; }
      if (t.dataset.tok != null) { c.sel.pick = { kind: t.dataset.kind, tok: t.dataset.tok }; return true; }
      return false;
    }
  };

  /* ============================================================ 06 mrope */
  FIG.mrope = {
    render(el, c) {
      const p = c.plan, s = c.sel, E = root.Engine, m = E.MODELS.q25;
      const N = p.seqLen;
      if (s.i == null) s.i = p.textBefore + 1 + Math.floor(p.tokensPerSlice * 3.4);
      s.i = clamp(s.i, 0, N - 1);
      const pos = posOf(p, s.i);
      // ruler: seconds vs t positions
      const W = Math.min(c.W, 720), H = 150, x0 = 20, x1 = W - 20, dur = p.totalFrames / p.srcFps;
      const X = sec => x0 + (x1 - x0) * sec / dur;
      let r = svgOpen(W, H, 'Seconds ruler aligned with temporal positions');
      r += `<line class="ax" x1="${x0}" y1="40" x2="${x1}" y2="40"/>` + txt(x0, 26, 'seconds', 'sm', 'start');
      const stepS = dur <= 12 ? 1 : dur <= 30 ? 5 : dur <= 120 ? 10 : 60;
      for (let sec = 0; sec <= dur + 1e-9; sec += stepS) r += `<line class="tick" x1="${X(sec)}" y1="36" x2="${X(sec)}" y2="44"/>` + (X(sec) < x1 - 10 ? txt(X(sec), 58, String(sec), 'sm') : '');
      r += `<line class="ax" x1="${x0}" y1="100" x2="${x1}" y2="100"/>` + txt(x0, 124, 't position (video block, minus offset)', 'sm', 'start');
      for (let k = 0; k < p.gridT; k++) {
        const sec = p.sliceTimes[k], xx = X(sec), sel = pos.kind === 'video' && pos.slice === k;
        r += `<line class="link${sel ? ' on' : ''}" x1="${xx}" y1="44" x2="${xx}" y2="96"/>`;
        if (p.gridT <= 16 || sel || k === p.gridT - 1 || k === 0) r += `<text class="sm${sel ? ' acc' : ''}" x="${xx}" y="${sel ? 90 : 90}" text-anchor="middle">${p.tPos[k]}</text>`;
        r += `<circle class="dot${sel ? ' on' : ''}" cx="${xx}" cy="100" r="${sel ? 5 : 3}"/>`;
      }
      r += txt(x1, 140, `slice = ${p.secondPerGrid.toFixed(2)} s → t steps by ${(p.secondPerGrid * 2).toFixed(2)}`, 'sm', 'end');
      r += '</svg>';
      // picker
      const pk = `<div class="picker"><label for="mr-i">Token <b>${fmt(s.i)}</b> of ${fmt(N)}</label><input id="mr-i" type="range" min="0" max="${N - 1}" step="1" value="${s.i}" data-pick="1">
        <div class="trip"><span class="kind">${pos.label}</span><span class="t">t <b>${pos.t}</b></span><span class="h">h <b>${pos.h}</b></span><span class="w">w <b>${pos.w}</b></span></div></div>`;
      // dials
      const cols = c.W < 420 ? 8 : 16, sz = Math.floor(Math.min(c.W, 720) / cols) - 4, rows = 64 / cols;
      let dz = svgOpen(cols * (sz + 4), rows * (sz + 4) + 20, '64 rotary dials of one attention head for the selected token', 'fg dials');
      for (let j = 0; j < 64; j++) {
        const ax = E.mropeAxis(m, j), pv = pos[ax], ang = (pv * E.invFreq(m, j)) % (2 * Math.PI);
        const cx = (j % cols) * (sz + 4) + sz / 2 + 2, cy = Math.floor(j / cols) * (sz + 4) + sz / 2 + 2, R = sz / 2 - 2;
        const hl = c.step === 3 || c.step === 4 || (c.step === 1 && ax !== 't') || (c.step === 2 && ax === 't') || c.step === 0;
        dz += `<g class="dial ${ax}${hl ? '' : ' faint'}"><circle cx="${cx}" cy="${cy}" r="${R}"/><line x1="${cx}" y1="${cy}" x2="${(cx + R * Math.cos(ang - Math.PI / 2)).toFixed(2)}" y2="${(cy + R * Math.sin(ang - Math.PI / 2)).toFixed(2)}"/></g>`;
      }
      dz += `<text class="sm" x="2" y="${rows * (sz + 4) + 16}">dials 0–15 turn with t (fastest) · 16–39 with h · 40–63 with w</text></svg>`;
      // budget
      const bud = `<div class="budget"><span>after the video, the next text position is</span><span><b class="acc">${p.nextOfficial}</b> official Qwen code (max + 1)</span><span><b>${p.nextTf524}</b> transformers 5.24.1 (max(h, w) only)</span><span>${fmt(p.videoTokens)} video tokens used only ${fmt(p.nextOfficial - p.start)} positions</span></div>`;
      el.innerHTML = r + pk + dz + (c.step >= 4 ? bud : '');
    },
    input(t, c) { if (t.dataset.pick) { c.sel.i = +t.value; return true; } return false; },
    click(t, c) { return false; }
  };
  function posOf(p, i) {
    const vs = p.textBefore + 1, ve = vs + p.videoTokens;
    if (i < p.textBefore) return { kind: 'text', label: 'text token', t: i, h: i, w: i };
    if (i === p.textBefore) return { kind: 'text', label: '<|vision_start|>', t: i, h: i, w: i };
    if (i < ve) { const q = root.Engine.videoTokenPos(p, i - vs); return { kind: 'video', label: `video · slice ${q.slice}, row ${q.row}, col ${q.col}`, slice: q.slice, t: q.t, h: q.h, w: q.w }; }
    const off = i - ve, base = p.nextOfficial; // official convention
    const lab = off === 0 ? '<|vision_end|>' : 'text token';
    return { kind: 'text', label: lab, t: base + off, h: base + off, w: base + off };
  }

  root.FIG = FIG; root.FIGH = { esc, fmt, clamp, svgOpen, box, txt, arrow, on, paintFrame, sliceTime, gridLines, css, fmtBig, posOf, qTokens };
})(typeof window !== 'undefined' ? window : globalThis);
