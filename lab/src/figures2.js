/* Figures for chapters 07-13. */
(function (root) {
  'use strict';
  const FIG = root.FIG, H_ = root.FIGH;
  const { esc, fmt, clamp, svgOpen, box, txt, arrow, on, paintFrame, sliceTime, css } = H_;

  /* ============================================================ 07 layer */
  FIG.layer = {
    render(el, c) {
      const W = Math.min(c.W, 640), S = c.step;
      const H = 534;
      let d = svgOpen(W, H, 'One decoder layer: RMSNorm, Q K V projections, MRoPE, causal attention, output projection, add, RMSNorm, SwiGLU MLP, add');
      const bx = 64, bw = W - bx - 10;           // working column
      d += `<line class="bus" x1="26" y1="8" x2="26" y2="${H - 8}"/>`;
      d += `<text class="sm" x="16" y="${H / 2}" transform="rotate(-90 16 ${H / 2})" text-anchor="middle">residual stream · N × 2,048</text>`;
      const row = (y, h, label, sub, active, cls) => box(bx, y, bw, h, (cls || 'n') + on(active)) + txt(bx + bw / 2, y + (sub ? h / 2 - 3 : h / 2 + 5), label, 'lb') + (sub ? txt(bx + bw / 2, y + h / 2 + 14, sub, 'sm') : '');
      // read
      d += `<path class="ar${on(S === 0)}" d="M26 30 H${bx - 4}" marker-end="url(#ah)"/>`;
      d += row(12, 36, 'RMSNorm', '', S === 0);
      // projections
      const pw = (bw - 16) / 3, py = 64;
      const narrow = pw < 120;
      [['Q', narrow ? '16 × 128' : '16 heads × 128'], ['K', narrow ? '2 × 128' : '2 heads × 128'], ['V', narrow ? '2 × 128' : '2 heads × 128']].forEach((q, i) => {
        const x = bx + i * (pw + 8);
        d += box(x, py, pw, 44, (i === 0 ? 'n' : 'n mem') + on(S === 1)) + txt(x + pw / 2, py + 19, q[0], 'lb') + txt(x + pw / 2, py + 36, q[1], 'sm');
      });
      d += arrow(bx + bw / 2, 50, bx + bw / 2, py - 2);
      // rope
      d += row(122, 34, 'MRoPE rotates Q and K', '', S === 2);
      // attention heatmap
      const hy = 170, hs = Math.min(120, bw * 0.34), n = 8, cell = hs / n;
      d += box(bx, hy, bw, hs + 30, 'n' + on(S === 3 || S === 4));
      d += txt(bx + 10, hy + 18, 'softmax(QKᵀ/√128 + causal mask) · V', 'sm', 'start');
      const hx = bx + 12, hy0 = hy + 24;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const w = j <= i ? Math.exp(-0.6 * (i - j)) * (j === 0 ? 1.6 : 1) : 0;
        const z = j <= i ? clamp(w / 1.6, 0.08, 1) : 0;
        d += `<rect x="${hx + j * cell}" y="${hy0 + i * cell}" width="${cell - 1}" height="${cell - 1}" class="${j <= i ? 'hm' : 'hmx'}" style="opacity:${j <= i ? (0.15 + 0.85 * z).toFixed(2) : 1}"/>`;
      }
      const gx = hx + hs + 18;
      d += txt(gx, hy0 + 12, 'rows: queries', 'sm', 'start') + txt(gx, hy0 + 30, 'columns: keys', 'sm', 'start') + txt(gx, hy0 + 48, 'grey: future (masked)', 'sm', 'start') + txt(gx, hy0 + 66, 'ILLUSTRATIVE weights', 'sm', 'start');
      // GQA
      const gy = hy + hs + 44;
      d += box(bx, gy, bw, 84, 'n' + on(S === 1 || S === 4));
      const qw = (bw - 24) / 16;
      for (let h = 0; h < 16; h++) d += `<rect class="qh" x="${bx + 12 + h * qw}" y="${gy + 10}" width="${qw - 2}" height="14" rx="2"/>`;
      for (let g = 0; g < 2; g++) {
        const kx = bx + 12 + (g * 8 + 3.5) * qw - 10;
        d += `<rect class="kvh" x="${kx}" y="${gy + 44}" width="${qw * 1 + 20}" height="14" rx="2"/>`;
        for (let h = g * 8; h < g * 8 + 8; h++) d += `<line class="thin" x1="${bx + 12 + h * qw + qw / 2 - 1}" y1="${gy + 24}" x2="${kx + (qw + 20) / 2}" y2="${gy + 44}"/>`;
      }
      d += txt(bx + bw - 8, gy + 76, bw < 360 ? '16 query heads share 2 KV heads' : '16 query heads (white) share 2 KV heads (yellow)', 'sm', 'end');
      // output + add
      const oy = gy + 98;
      d += row(oy, 34, 'concat 16 heads → o_proj (2,048)', '', S === 4);
      d += `<path class="ar${on(S === 5)}" d="M${bx - 4} ${oy + 17} H30" marker-end="url(#ah)"/>` + `<circle class="plus${on(S === 5)}" cx="26" cy="${oy + 17}" r="9"/>` + txt(26, oy + 22, '+', 'lb');
      // mlp
      const my = oy + 50;
      d += `<path class="ar${on(S === 6)}" d="M26 ${my + 8} H${bx - 4}" marker-end="url(#ah)"/>`;
      d += row(my, 52, 'RMSNorm → SwiGLU MLP', '2,048 → 11,008 → 2,048 · this token only', S === 6);
      d += `<path class="ar${on(S === 6)}" d="M${bx - 4} ${my + 40} H30" marker-end="url(#ah)"/>` + `<circle class="plus${on(S === 6)}" cx="26" cy="${my + 40}" r="9"/>` + txt(26, my + 45, '+', 'lb');
      d += '</svg>';
      el.innerHTML = d + `<div class="pcount"><span>attention <b>9.44 M</b></span><span>MLP <b>67.6 M</b></span><span>norms <b>4 k</b></span><span>per layer <b>77.1 M</b></span></div>`;
    }
  };

  /* ============================================================ 08 stack */
  FIG.stack = {
    render(el, c) {
      const s = c.sel, S = c.step;
      s.layer = s.layer == null ? 18 : s.layer;
      if (S === 4 && s.fromStep !== 4) { s.layer = 20; s.fromStep = 4; }
      const W = Math.min(c.W, 640), H = 380, cols = ['sys', 'user', 'v0', 'v0', 'v1', 'v1', 'v2', 'v2', 'q', 'q', 'asst', 'out'];
      const x0 = 34, cw = (W - x0 - 8) / cols.length, y0 = 16, rh = (H - 70) / 36;
      let d = svgOpen(W, H, 'Grid of 12 positions by 36 layers, residual stream upward and attention sideways');
      for (let l = 0; l < 36; l++) {
        const y = y0 + (35 - l) * rh;
        const sel = l === s.layer;
        cols.forEach((k, i) => {
          d += `<rect class="cell ${k[0] === 'v' ? 'v' : 't'}${sel ? ' sel' : ''}" x="${x0 + i * cw + 1}" y="${y}" width="${cw - 2}" height="${rh - 1}"/>`;
        });
        if (l % 5 === 0 || l === 35) d += txt(x0 - 6, y + rh - 1, String(l + 1), 'sm', 'end');
      }
      // upward arrow on last column
      if (S >= 1) d += `<path class="ar${on(S === 1)}" d="M${x0 + 11.5 * cw} ${y0 + 36 * rh + 4} V${y0 - 2}" marker-end="url(#ah)"/>`;
      // sideways arcs at selected layer from 'out' column to earlier ones
      if (S >= 2) {
        const y = y0 + (35 - s.layer) * rh + rh / 2;
        [2, 4, 6, 8].forEach(i => { d += `<path class="arc${on(S === 2 || S === 4)}" d="M${x0 + 11.5 * cw} ${y} Q ${x0 + (i + 11.5) / 2 * cw} ${y - 30} ${x0 + (i + 0.5) * cw} ${y}" marker-end="url(#ah)"/>`; });
      }
      const lab = W < 520 ? ['sys', '', 's0', '', 's1', '', 's2', '', 'q', '', '', 'next'] : ['system', 'user', 'slice 0', '', 'slice 1', '', 'slice 2', '', 'question', '', 'asst.', 'next'];
      lab.forEach((t, i) => { if (t) d += `<text class="sm" x="${x0 + (i + (/^s(lice )?\d/.test(t) ? 1 : 0.5)) * cw}" y="${H - 34}" text-anchor="middle">${t}</text>`; });
      d += txt(x0, H - 12, 'positions →   layers ↑ (1 = bottom)', 'sm', 'start');
      d += '</svg>';
      const band = s.layer < 12 ? ['early (1–12)', 'local and low-level features of each token; visual tokens still close to the merger output'] :
        s.layer < 24 ? ['middle (13–24)', 'object and relation information is reported to be most decodable here in LLaVA-style models'] :
          ['late (25–36)', 'shaping the next-token choice; the logit lens starts to show the answer'];
      const lens = s.layer < 12 ? ['the', '\\n', ' a'] : s.layer < 24 ? [' car', ' red', '{'] : ['{', '```', ' The'];
      const ctrl = `<div class="picker"><label for="st-l">Layer <b>${s.layer + 1}</b> of 36</label><input id="st-l" type="range" min="0" max="35" step="1" value="${s.layer}" data-layer="1"></div>
        <div class="info"><b>${band[0]}</b>: ${band[1]}. <span class="tag">NOT FIXED YET for Qwen2.5-VL</span>${S >= 4 ? `<br>Logit lens at this layer, last position, box task: top tokens ${lens.map(x => `<code>${esc(x)}</code>`).join(' ')} <span class="tag">ILLUSTRATIVE</span>` : ''}</div>
        <div class="pmass"><div class="mrow"><span>embedding table</span><span class="mbar"><i style="width:${(311 / 2775 * 100).toFixed(1)}%"></i></span><span class="mv">311 M</span></div>
        <div class="mrow"><span>36 layers</span><span class="mbar"><i style="width:100%"></i></span><span class="mv">2,775 M</span></div>
        <div class="mrow"><span>vision + merger</span><span class="mbar"><i style="width:${(669 / 2775 * 100).toFixed(1)}%"></i></span><span class="mv">669 M</span></div></div>`;
      el.innerHTML = d + ctrl;
    },
    input(t, c) { if (t.dataset.layer) { c.sel.layer = +t.value; return true; } return false; }
  };

  /* ============================================================ 09 kv */
  FIG.kv = {
    render(el, c) {
      const p = c.plan, s = c.sel, S = c.step, E = root.Engine;
      if (s.phase == null) s.phase = 'prefill';
      s.dec = s.dec || 0;
      const prompt = p.seqLen, gen = s.phase === 'empty' ? 0 : s.dec, inCache = s.phase === 'empty' ? 0 : prompt + gen;
      const W = Math.min(c.W, 720);
      // shelves
      const H = 250, x0 = 46, x1 = W - 8, y0 = 18, rows = 36, rh = (H - 46) / rows;
      const cap = Math.max(prompt + 400, prompt * 1.15);
      const X = n => x0 + (x1 - x0) * n / cap;
      let d = svgOpen(W, H, 'KV cache: 36 layers, each with keys and values for every cached token');
      const segs = [[0, p.textBefore + 1, 'ctx'], [p.textBefore + 1, p.textBefore + 1 + p.videoTokens, 'cv'], [p.textBefore + 1 + p.videoTokens, prompt, 'ctx'], [prompt, prompt + gen, 'cg']];
      for (let l = 0; l < rows; l++) {
        const y = y0 + (rows - 1 - l) * rh;
        d += `<rect class="shelf" x="${x0}" y="${y}" width="${x1 - x0}" height="${rh - 1}"/>`;
        segs.forEach(([a, b, k]) => { const bb = Math.min(b, inCache); if (bb > a) d += `<rect class="${k}" x="${X(a)}" y="${y}" width="${Math.max(0.8, X(bb) - X(a))}" height="${rh - 1}"/>`; });
        if (l === 0 || l === 35 || l === 17) d += txt(x0 - 6, y + rh - 1, 'L' + (l + 1), 'sm', 'end');
      }
      if (S >= 2 && gen > 0) d += `<line class="newcol" x1="${X(inCache) + 1}" y1="${y0 - 4}" x2="${X(inCache) + 1}" y2="${y0 + rows * rh + 2}"/>`;
      d += txt(x0, H - 14, `K and V for ${fmt(inCache)} tokens × 36 layers = ${E.fmtBytes(inCache * p.kvPerToken)}`, 'sm', 'start');
      d += txt(x1, H - 14, gen ? `+${gen} generated` : '', 'sm', 'end');
      d += '</svg>';
      const ctl = `<div class="btns"><button data-act="prefill">Prefill prompt</button><button data-act="dec1">Decode 1 token</button><button data-act="dec30">Decode 30 (one box)</button><button data-act="reset">Empty</button></div>
        <p class="cap">legend: <span class="sw ctx"></span> text <span class="sw cv"></span> video <span class="sw cg"></span> generated · every token adds ${E.fmtBytes(p.kvPerToken)} (all 36 layers)</p>`;
      // growth chart
      const gw = W, gh = 210, g0 = 52, g1 = gw - 12, gy0 = 14, gy1 = gh - 34;
      const durs = []; for (let t = 2; t <= 600; t += (t < 60 ? 2 : 10)) durs.push(t);
      const pts = durs.map(t => { try { const q = E.videoPlan({ width: p.width, height: p.height, duration: t, srcFps: p.srcFps, fps: p.fps, textBefore: p.textBefore, textAfter: p.textAfter }); return [t, q.kvBytes / 2 ** 30, q.nframes]; } catch (e) { return null; } }).filter(Boolean);
      const weights = E.MODELS.q25.params.total * 2 / 2 ** 30, gpu = 16e9 / 2 ** 30;
      const ymax = Math.max(gpu * 1.08, weights + Math.max(...pts.map(q => q[1])) * 1.05);
      const GX = t => g0 + (g1 - g0) * Math.log(t / 2) / Math.log(600 / 2), GY = v => gy1 - (gy1 - gy0) * v / ymax;
      let ch = svgOpen(gw, gh, 'Memory needed versus video length: weights plus KV cache, against a 16 GB GPU');
      ch += `<rect class="wband" x="${g0}" y="${GY(weights)}" width="${g1 - g0}" height="${gy1 - GY(weights)}"/>`;
      ch += `<path class="kvarea" d="M${GX(pts[0][0])} ${GY(weights)} ${pts.map(q => `L${GX(q[0]).toFixed(1)} ${GY(weights + q[1]).toFixed(1)}`).join(' ')} L${GX(pts[pts.length - 1][0])} ${GY(weights)} Z"/>`;
      ch += `<line class="gpu" x1="${g0}" y1="${GY(gpu)}" x2="${g1}" y2="${GY(gpu)}"/>` + txt(g0 + 6, GY(gpu) - 6, W < 520 ? '16 GB GPU' : '16 GB GPU (weights + cache must fit; activations not shown)', 'sm', 'start');
      ch += txt(g0 + 6, GY(weights / 2) + 4, `weights ${weights.toFixed(1)} GiB`, 'sm', 'start');
      const cur = clamp(p.duration, 2, 600), cq = E.videoPlan({ width: p.width, height: p.height, duration: cur, srcFps: p.srcFps, fps: p.fps, textBefore: p.textBefore, textAfter: p.textAfter });
      ch += `<circle class="dot on" cx="${GX(cur)}" cy="${GY(weights + cq.kvBytes / 2 ** 30)}" r="5"/>`;
      ch += txt(clamp(GX(cur), g0 + 70, g1 - 70), GY(weights + cq.kvBytes / 2 ** 30) - 10, `your clip: +${E.fmtBytes(cq.kvBytes)} cache`, 'sm acc');
      (W < 520 ? [2, 10, 60, 600] : [2, 10, 30, 60, 120, 300, 600]).forEach(t => { ch += `<line class="tick" x1="${GX(t)}" y1="${gy1}" x2="${GX(t)}" y2="${gy1 + 5}"/>` + txt(GX(t), gy1 + 18, t < 60 ? t + ' s' : (t / 60) + ' min', 'sm'); });
      [0, 4, 8, 12, 16].forEach(v => { if (v <= ymax) ch += txt(g0 - 6, GY(v) + 4, v + ' GiB', 'sm', 'end'); });
      const capAt = pts.find(q => q[2] >= 768);
      if (capAt) ch += `<line class="capl" x1="${GX(capAt[0])}" y1="${gy0}" x2="${GX(capAt[0])}" y2="${gy1}"/>` + txt(GX(capAt[0]) - 4, GY(weights) - 8, '768-frame cap', 'sm', 'end');
      ch += '</svg>';
      // comparison cards
      const cards = `<div class="cards">
        <div class="card"><b>Weights</b><span>fixed numbers learned in training, shared by every input</span><span class="k">${(E.MODELS.q25.params.total / 1e9).toFixed(2)} B params · ${weights.toFixed(1)} GiB</span></div>
        <div class="card"><b>Input embedding</b><span>one 2,048 vector per token at the bottom (table row or merger output)</span><span class="k">${fmt(p.seqLen)} × 2,048 · used once</span></div>
        <div class="card"><b>Hidden states</b><span>the residual stream inside a layer; thrown away after use</span><span class="k">N × 2,048 per layer · transient</span></div>
        <div class="card mem"><b>KV cache</b><span>keys (rotated) and values of every past token, every layer; kept</span><span class="k">${fmt(p.seqLen)} × 36 × 512 · ${E.fmtBytes(p.kvBytes)}</span></div></div>`;
      // the only channel: what a new token can read from an earlier one
      let oc = '';
      if (S === 0) {
        const ow = Math.min(c.W, 600), L = 3, rowH = 58;
        oc = svgOpen(ow, 30 + L * rowH, 'At every layer a new token reads only the key and value of an earlier token');
        const ex = 10, nx = ow - 150;
        for (let l = 0; l < L; l++) {
          const y = 14 + (L - 1 - l) * rowH;
          oc += box(ex, y, 140, 40, 'n') + txt(ex + 8, y + 16, `earlier token · L${l === 2 ? 36 : l + 1}`, 'sm', 'start');
          oc += `<rect class="kvh" x="${ex + 8}" y="${y + 22}" width="28" height="12" rx="2"/><rect class="kvh" x="${ex + 40}" y="${y + 22}" width="28" height="12" rx="2"/>`;
          oc += txt(ex + 22, y + 32, 'K', 'sm') + txt(ex + 54, y + 32, 'V', 'sm');
          oc += txt(ex + 104, y + 32, 'q, mlp ✕', 'sm');
          oc += box(nx, y, 140, 40, 'n on') + txt(nx + 70, y + 25, 'new token · attention', 'sm');
          oc += arrow(ex + 70, y + 28, nx - 4, y + 22, 'ar on');
        }
        oc += '</svg>';
      }
      el.innerHTML = (S === 0 ? oc : '') + d + ctl + (S >= 3 ? ch : '') + (S === 0 || S >= 4 ? cards : '');
    },
    click(t, c) {
      const a = t.dataset.act; if (!a) return false;
      const s = c.sel;
      if (a === 'prefill') { s.phase = 'prefill'; s.dec = 0; }
      if (a === 'dec1') { s.phase = 'prefill'; s.dec = (s.dec || 0) + 1; }
      if (a === 'dec30') { s.phase = 'prefill'; s.dec = (s.dec || 0) + 30; }
      if (a === 'reset') { s.phase = 'empty'; s.dec = 0; }
      return true;
    }
  };

  /* ============================================================ 10 output */
  FIG.output = {
    render(el, c) {
      const p = c.plan, s = c.sel, S = c.step, Sc = root.Scene;
      const k = Math.min(2, p.gridT - 1), t0 = sliceTime(p, k);
      const b = Sc.boxAt(Sc.OBJECTS[0], t0).map((v, i) => Math.round(v * (i % 2 ? p.rh / 360 : p.rw / 640)));
      const json = `{"bbox_2d": [${b.join(', ')}], "label": "red car"}`;
      const toks = json.match(/\d|\s?[A-Za-z_]+|[^\sA-Za-z\d]/g) || [];
      s.n = s.n == null ? toks.length : clamp(s.n, 0, toks.length);
      const W = Math.min(c.W, 640), nar = W < 520;
      const lg = [['{', 0.62], [' The', 0.14], ['```', 0.09], ['[', 0.06], [' I', 0.04], ['…', 0.05]];
      let d;
      if (!nar) {
        d = svgOpen(W, 170, 'Last hidden vector, final norm, multiply by the tied embedding table, logits, softmax, next token');
        d += `<rect class="tok${on(S === 0)}" x="8" y="20" width="${W * 0.2}" height="18" rx="3"/>` + txt(8 + W * 0.1, 56, 'last vector', 'sm');
        d += arrow(12 + W * 0.2, 29, W * 0.26, 29);
        d += box(W * 0.27, 6, W * 0.2, 46, 'n' + on(S === 1)) + txt(W * 0.37, 26, 'norm · Eᵀ', 'lb') + txt(W * 0.37, 42, 'tied table', 'sm');
        d += arrow(W * 0.47 + 4, 29, W * 0.53, 29);
        lg.forEach((q, i) => { const bw = (W * 0.3) * q[1] / 0.62; d += `<rect class="lgb${i === 0 && S >= 2 ? ' on' : ''}" x="${W * 0.55}" y="${8 + i * 16}" width="${bw}" height="12" rx="2"/>` + `<text class="sm" x="${W * 0.55 + bw + 4}" y="${18 + i * 16}">${esc(q[0])} ${(q[1] * 100).toFixed(0)}%</text>`; });
        d += txt(W * 0.55, 118, '151,936 logits → softmax (top 6, ILLUSTRATIVE)', 'sm', 'start');
        d += `<path class="ar${on(S === 3)}" d="M${W * 0.75} 126 V150 H20 V44" marker-end="url(#ah)"/>` + txt(W * 0.4, 164, 'append the token, run 36 layers again, +1 KV column', 'sm');
      } else {
        d = svgOpen(W, 250, 'Last hidden vector, final norm, multiply by the tied embedding table, logits, softmax, next token');
        d += `<rect class="tok${on(S === 0)}" x="8" y="8" width="${W * 0.36}" height="18" rx="3"/>` + txt(W * 0.36 + 16, 22, 'last vector (2,048)', 'sm', 'start');
        d += arrow(8 + W * 0.18, 28, 8 + W * 0.18, 42);
        d += box(8, 46, W * 0.5, 42, 'n' + on(S === 1)) + txt(8 + W * 0.25, 66, 'norm · Eᵀ', 'lb') + txt(8 + W * 0.25, 81, 'tied table', 'sm');
        d += arrow(8 + W * 0.18, 90, 8 + W * 0.18, 104);
        lg.forEach((q, i) => { const bw = (W * 0.55) * q[1] / 0.62; d += `<rect class="lgb${i === 0 && S >= 2 ? ' on' : ''}" x="8" y="${108 + i * 17}" width="${bw}" height="12" rx="2"/>` + `<text class="sm" x="${bw + 14}" y="${118 + i * 17}">${esc(q[0])} ${(q[1] * 100).toFixed(0)}%</text>`; });
        d += txt(8, 226, '151,936 logits → softmax (top 6, ILLUSTRATIVE)', 'sm', 'start');
        d += txt(8, 244, '↻ append, run 36 layers again, +1 KV column', 'sm', 'start');
      }
      d += '</svg>';
      // typed output
      let ty = '<div class="typed">';
      toks.forEach((tk, i) => { ty += `<span class="ot${i < s.n ? '' : ' fut'}${/\d/.test(tk) ? ' dg' : ''}${i === s.n - 1 ? ' on' : ''}">${esc(tk.replace(/^ /, '·'))}</span>`; });
      ty += '</div>';
      const kvAdd = root.Engine.fmtBytes(s.n * p.kvPerToken);
      const pk = `<div class="picker"><label for="out-n">Decode step <b>${s.n}</b> of ${toks.length} · cache +${kvAdd}</label><input id="out-n" type="range" min="0" max="${toks.length}" step="1" value="${s.n}" data-n="1"></div>`;
      const fr = `<div class="frame"><canvas class="cv"></canvas><span class="dim">resized frame ${p.rw}×${p.rh}, slice ${k} · box in its pixels</span></div>`;
      el.innerHTML = d + pk + ty + '<p class="cap">digits are single tokens (Qwen tokenizer); other token boundaries here are approximate</p>' + (S >= 4 ? fr : '');
      if (S >= 4) {
        const acc = css('--acc');
        paintFrame(el.querySelector('.cv'), p, t0, (g, sc) => {
          if (s.n >= toks.length - 8) { g.strokeStyle = acc; g.lineWidth = 3 / sc; g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); }
          g.fillStyle = acc; g.font = `${14 / sc * 1.4}px Inter, sans-serif`;
          g.fillText(`(${b[0]}, ${b[1]})`, b[0], b[1] - 6 / sc);
        });
      }
    },
    input(t, c) { if (t.dataset.n) { c.sel.n = +t.value; return true; } return false; }
  };

  /* ============================================================ 11 tasks */
  const TASKS = {
    caption: { q: 'Describe what happens in this video.', a: 'A red car drives along the lower lane, waits at a red light, then continues; a blue car passes the other way and a yellow van stays parked.', focus: 'all' },
    box: { q: 'Find the red car in the first second and give its box.', a: null, focus: 'box' },
    when: { q: 'When does the red car stop? Answer in seconds.', a: 'The red car is stopped from about 3.0 to 5.0 seconds.', focus: 'when' },
    track: { q: 'Track the red car: give its ID and box in every frame.', a: null, focus: 'track' }
  };
  FIG.tasks = {
    render(el, c) {
      const p = c.plan, s = c.sel, Sc = root.Scene;
      const keys = Object.keys(TASKS);
      s.task = s.task || keys[c.step] || 'track';
      if (s.fromStep !== c.step) { s.task = keys[c.step] || s.task; s.fromStep = c.step; }
      const T = TASKS[s.task];
      const car = Sc.OBJECTS[0];
      const bAt = k => Sc.boxAt(car, sliceTime(p, k)).map((v, i) => Math.round(v * (i % 2 ? p.rh / 360 : p.rw / 640)));
      let ans = T.a;
      if (s.task === 'box') ans = `{"bbox_2d": [${bAt(0).join(', ')}], "label": "red car"}`;
      if (s.task === 'track') ans = [0, 1, 2].filter(k => k < p.gridT).map(k => `Frame ${2 * k}: ID 1 [${bAt(k).join(', ')}]`).join('\n') + '\n…';
      const seg = `<div class="seg" role="tablist">${keys.map(k => `<button role="tab" aria-selected="${k === s.task}" class="${k === s.task ? 'on' : ''}" data-task="${k}">${k === 'caption' ? 'Caption' : k === 'box' ? 'Box' : k === 'when' ? 'When' : 'Track'}</button>`).join('')}</div>`;
      const qa = `<div class="qa"><p><span class="role">user</span> [video: ${fmt(p.videoTokens)} tokens] ${esc(T.q)}</p><p class="ansr"><span class="role">model</span> <span class="mono">${esc(ans)}</span></p><p class="cap">answer and heat: ILLUSTRATIVE · geometry from the scene</p></div>`;
      const show = [...new Set([0, Math.min(1, p.gridT - 1), Math.min(2, p.gridT - 1), Math.min(3, p.gridT - 1), Math.min(4, p.gridT - 1), p.gridT - 1])];
      let th = '<div class="thumbs six">';
      show.forEach(k => { th += `<figure class="th"><canvas class="tcv" data-k="${k}"></canvas><figcaption>slice ${k} · ${p.sliceTimes[k].toFixed(1)} s · t=${p.tPos[k]}</figcaption></figure>`; });
      th += '</div>';
      const why = {
        caption: 'Each answer word may attend to all video tokens; heat is spread over every moving object.',
        box: 'The digits must read the car\'s tokens in the first slice and their (h, w) positions; the numbers are pixels of the resized frame.',
        when: 'Seconds come from t positions: slices at t = 6, 8, 10 (3 to 5 s) show the car not moving. The tempo lives in the gaps between t values.',
        track: 'Each frame\'s box must read that slice\'s car tokens, and "ID 1" must stay attached to the same car across slices the vision encoder never linked.'
      }[s.task];
      el.innerHTML = qa + th + `<p class="info">${esc(why)}</p>`;
      el.querySelectorAll('.tcv').forEach(cv => {
        const k = +cv.dataset.k, t0 = sliceTime(p, k), sec = p.sliceTimes[k];
        paintFrame(cv, p, t0, (g) => {
          const heat = (o, a) => { Sc.tokenCells(o, t0, p.rw, p.rh, 28).forEach(([r, cc]) => { g.fillStyle = `rgba(36,86,224,${a})`; g.fillRect(cc * 28, r * 28, 28, 28); }); };
          if (s.task === 'caption') Sc.OBJECTS.forEach(o => heat(o, 0.32));
          if (s.task === 'box' && k === 0) heat(car, 0.55);
          if (s.task === 'when') heat(car, (sec >= 2.6 && sec <= 5.2) ? 0.6 : 0.15);
          if (s.task === 'track') heat(car, 0.5);
        });
      });
    },
    click(t, c) { if (t.dataset.task) { c.sel.task = t.dataset.task; return true; } return false; }
  };

  /* ============================================================ 12 qwen3 */
  FIG.qwen3 = {
    render(el, c) {
      const p = c.plan, q = c.plan3, E = root.Engine, S = c.step;
      const r = (k, a, b, hi) => `<tr${hi ? ' class="on"' : ''}><td>${k}</td><td>${a}</td><td>${b}</td></tr>`;
      const tb = `<div class="scroll"><table class="cmp"><thead><tr><th></th><th>Qwen2.5-VL-3B</th><th>Qwen3-VL-4B</th></tr></thead><tbody>
        ${r('vision encoder', 'own ViT, 32 layers, width 1,280', 'SigLIP2-Large, 24 layers, width 1,024', S === 0)}
        ${r('patch / token', '14 px / 28×28 px', '16 px / 32×32 px', S === 0)}
        ${r('ViT attention', '28 window + 4 full blocks, within each slice', 'full attention within each slice (2D RoPE + interpolated absolute positions)', S === 0)}
        ${r('extra visual paths', 'none', 'DeepStack: ViT 5, 11, 17 → added after LLM layers 0, 1, 2', S === 1)}
        ${r('position dials', 'chunked t16 · h24 · w24', 'interleaved t24 · h20 · w20', S === 2)}
        ${r('time', 't positions = 2 × seconds', '"&lt;3.0 seconds&gt;" text before each slice', S === 3)}
        ${r('decoder', '36 layers, width 2,048, 16 q / 2 kv heads', '36 layers, width 2,560, 32 q / 8 kv heads', S === 4)}
        ${r('KV per token', '<b>36 KiB</b>', '<b>144 KiB</b>', S === 4)}
        ${r('native context', '32,768 trained (128,000 max positions)', '262,144 (256K)', false)}
        <tr class="sub"><td colspan="3">your clip: ${p.width}×${p.height}, ${p.duration} s, ${p.fps} fps</td></tr>
        ${r('resized frame', `${p.rw}×${p.rh}`, `${q.rw}×${q.rh}`, S === 0)}
        ${r('tokens per slice', fmt(p.tokensPerSlice), fmt(q.tokensPerSlice), S === 0)}
        ${r('video tokens', fmt(p.videoTokens), fmt(q.videoTokens) + ` + ≈${fmt(q.seqLen - q.videoTokens - q.textBefore - q.textAfter)} timestamp/marker tokens`, S === 3)}
        ${r('KV cache for the prompt', E.fmtBytes(p.kvBytes), E.fmtBytes(q.kvBytes), S === 4)}
        </tbody></table></div>`;
      // dial strips
      const W = Math.min(c.W, 720), cw = (W - 16) / 64;
      let d = svgOpen(W, 92, 'Axis of each of 64 dials: chunked in Qwen2.5-VL, interleaved in Qwen3-VL');
      [['q25', 'Qwen2.5-VL (chunked)'], ['q3', 'Qwen3-VL (interleaved)']].forEach(([id, name], row) => {
        const m = E.MODELS[id];
        for (let j = 0; j < 64; j++) d += `<rect class="ax-${E.mropeAxis(m, j)}" x="${8 + j * cw}" y="${16 + row * 40}" width="${cw - 1}" height="16"/>`;
        d += txt(8, 12 + row * 40, name, 'sm', 'start');
      });
      d += txt(W - 8, 88, 'fast dials ← → slow dials · ■ t ■ h ■ w', 'sm', 'end') + '</svg>';
      // deepstack
      const dw = Math.min(c.W, 560);
      let ds = svgOpen(dw, 150, 'DeepStack: three vision layers feed separate mergers whose outputs are added after decoder layers 0, 1, 2');
      const vx = 10, lx = dw * 0.58;
      for (let i = 0; i < 24; i++) ds += `<rect class="cell t${[5, 11, 17].includes(i) ? ' sel' : ''}" x="${vx}" y="${140 - (i + 1) * 5.4}" width="${dw * 0.22}" height="4.4"/>`;
      ds += txt(vx + dw * 0.11, 10, 'vision 24 layers', 'sm');
      for (let i = 0; i < 6; i++) ds += `<rect class="cell v${i < 3 ? ' sel' : ''}" x="${lx}" y="${140 - (i + 1) * 20}" width="${dw * 0.36}" height="16"/>` + txt(lx + dw * 0.36 + 4, 140 - (i + 1) * 20 + 12, i < 3 ? `L${i}` : (i === 5 ? '… L35' : ''), 'sm', 'start');
      [5, 11, 17].forEach((v, i) => { ds += `<path class="arc${on(S === 1)}" d="M${vx + dw * 0.22} ${140 - (v + 1) * 5.4 + 2} C ${dw * 0.42} ${140 - (v + 1) * 5.4} ${dw * 0.44} ${140 - (i + 1) * 20 + 8} ${lx - 2} ${140 - (i + 1) * 20 + 8}" marker-end="url(#ah)"/>`; });
      ds += txt(dw * 0.4, 146, 'own merger each · added at video positions', 'sm');
      ds += '</svg>';
      el.innerHTML = tb + d + (S === 1 || S >= 3 ? ds : '');
    }
  };

  /* ============================================================ 13 identity */
  FIG.identity = {
    render(el, c) {
      const p = c.plan, S = c.step, Sc = root.Scene, car = Sc.OBJECTS[0];
      const ks = [...new Set([0, Math.floor((p.gridT - 1) / 2), p.gridT - 1])];
      let h = '<div class="thumbs three">';
      ks.forEach(k => { h += `<figure class="th"><canvas class="tcv" data-k="${k}"></canvas><figcaption>slice ${k} · ${Sc.tokenCells(car, sliceTime(p, k), p.rw, p.rh, 28).length} car tokens</figcaption></figure>`; });
      h += '</div>';
      const W = Math.min(c.W, 640), cw = (W - 16) / ks.length;
      let d = svgOpen(W, 230, 'Candidate homes of identity: object tokens with their cached keys and values, written ID tokens, attention links between them');
      d += txt(8, 14, 'A · the car\'s own tokens: keys and values at every layer', 'sm', 'start');
      // A: KV stacks of the car tokens per slice
      ks.forEach((k, i) => {
        const x = 8 + i * cw + cw * 0.18, w = cw * 0.64;
        d += txt(x + w / 2, 32, `slice ${k}`, 'sm');
        for (let l = 0; l < 6; l++) d += `<rect class="${S === 0 ? 'kvh' : 'cell v'}" x="${x}" y="${40 + l * 8}" width="${w}" height="6" rx="1"/>`;
      });
      // B: written ID chips under each slice
      const by = 150;
      ks.forEach((k, i) => {
        const x = 8 + i * cw + cw * 0.12, w = cw * 0.76;
        d += box(x, by, w, 26, 'n' + on(S === 1)) + `<text class="mono" x="${x + w / 2}" y="${by + 17}" text-anchor="middle">ID 1 [${k === 0 ? 'x1,y1,…' : '…'}]</text>`;
      });
      d += txt(8, by + 46, 'B · written identity: text tokens, also cached', 'sm', 'start');
      // C: links from later ID chips to earlier slices' car tokens
      if (S >= 2) {
        ks.forEach((k, i) => {
          const fx = 8 + i * cw + cw / 2;
          for (let j = 0; j <= i; j++) {
            const tx = 8 + j * cw + cw / 2;
            d += `<path class="arc${on(S === 2)}" d="M${fx} ${by - 2} C ${fx} ${by - 30} ${tx} ${118} ${tx} ${90}" marker-end="url(#ah)"/>`;
          }
        });
        d += txt(W - 8, 222, 'C · attention: each "ID 1" reads the car in this and earlier slices', 'sm', 'end');
      }
      d += '</svg>';
      // D: illustrative scatter of mid-layer vectors with a separating direction
      let sc = '';
      if (S >= 3) {
        const sw = Math.min(c.W, 360), sh = 170;
        sc = svgOpen(sw, sh, 'Illustrative scatter: token vectors of three objects in a middle layer, separable by a direction');
        let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
        const groups = [[0.28, 0.62, 'g1'], [0.58, 0.3, 'g2'], [0.78, 0.7, 'g3']];
        groups.forEach(([gx, gy, cls]) => { for (let i = 0; i < 16; i++) { const x = (gx + (rnd() - 0.5) * 0.22) * sw, y = (gy + (rnd() - 0.5) * 0.3) * (sh - 30) + 6; sc += `<circle class="pt ${cls}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4"/>`; } });
        sc += `<line class="probe" x1="${sw * 0.04}" y1="${(sh - 30) * 0.5 + 6}" x2="${sw * 0.96}" y2="${(sh - 30) * 0.44 + 6}"/>`;
        sc += txt(8, sh - 8, 'D · a direction that separates one ID from the rest? (ILLUSTRATIVE)', 'sm', 'start') + '</svg>';
      }
      el.innerHTML = h + d + sc + `<p class="info"><span class="tag">NOT FIXED YET</span> These are hypotheses. The real-tensors page measures C on your own clip: attention from each generated token to every slice, per layer.</p>`;
      const acc = css('--acc');
      el.querySelectorAll('.tcv').forEach(cv => {
        const k = +cv.dataset.k, t0 = sliceTime(p, k);
        paintFrame(cv, p, t0, (g, s2) => {
          Sc.tokenCells(car, t0, p.rw, p.rh, 28).forEach(([r, cc]) => { g.strokeStyle = acc; g.lineWidth = 2 / s2; g.strokeRect(cc * 28, r * 28, 28, 28); });
        });
      });
    }
  };
})(typeof window !== 'undefined' ? window : globalThis);
