/* Zoom deck: the input path of Qwen2.5-VL-3B at full detail, on an upper floor (y = 26), in the real order.
   P1 raw clip → P2 resize → P3 normalize → P4 slices + patch grid → P5 one 2×2 block as numbers →
   P6 the pixel matrix → P7 patch embedding → P8 windows + 2D RoPE  (then the 32 vision blocks on the main line)
   B1 merger output order → B2 chat template → B3 embedding table → B4 splice → B5 MRoPE positions → B6 who sees whom.
   The clip is drawn by this page (ILLUSTRATIVE); every number derived from it uses the real preprocessing rules
   (qwen-vl-utils 0.0.14, transformers 5.24.1, torch antialiased bicubic with a = -0.5, all checked in Python). */
(function () {
  'use strict';
  const L = window.L3D;
  if (!L || !window.THREE) return;
  const { T, V, P, box, put, reg, label, arrow, line, plane, flow, chip, dark, maxAniso, comps } = L;
  const scene = L.scene;
  const YD = 26;
  const fmt = n => Number(n).toLocaleString('en-US');
  const f3 = x => (Math.abs(x) < 5e-4 ? 0 : x).toFixed(3);
  const DECK = L.WALKS.deck;
  const TXT = dark ? '#ECEDEF' : '#15181D', TXT2 = dark ? '#B9BEC6' : '#4A505A', ACC = dark ? '#9DB6FF' : '#2456E0';

  /* ---------------------------------------------------------------- shared numbers */
  const pyRound = x => { const f = Math.floor(x), d = x - f; if (d > 0.5) return f + 1; if (d < 0.5) return f; return f % 2 === 0 ? f : f + 1; };
  const N = 300, FPS = 30, NK = 20;
  const IDX = Array.from({ length: NK }, (_, k) => pyRound(k * (N - 1) / (NK - 1)));
  const TS = IDX.map(i => i / FPS);
  const MU = [0.48145466, 0.4578275, 0.40821073], SD = [0.26862954, 0.26130258, 0.27577711];
  const CAR = { s: 4, R: 8, C: 9 };            // the 2x2 block we follow: slice 4, merged row 8, merged column 9
  CAR.unit = CAR.R * 23 + CAR.C;              // 193 within its slice
  CAR.tok = CAR.s * 299 + CAR.unit;           // video token 1,389 (0-based)
  CAR.pos = 15 + CAR.tok;                     // sequence position 1,404
  CAR.row0 = 1196 * CAR.s + 4 * CAR.unit;     // first row of pixel_values_videos: 5,556
  CAR.p = 2 * CAR.R; CAR.q = 2 * CAR.C;       // patch row 16, patch column 18 (top-left patch of the block)

  /* ---------------------------------------------------------------- the illustrative clip (drawn, not filmed) */
  function rr(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
  function drawBackground(g) {
    g.fillStyle = '#CFE0EA'; g.fillRect(0, 0, 640, 182);
    const bld = [[0, 38, 118, '#D9CFC0'], [118, 62, 92, '#C6B7A2'], [210, 22, 128, '#BCC6CF'], [338, 50, 104, '#D5CCBD'], [442, 30, 86, '#C8BBA7'], [528, 56, 112, '#B8C2CB']];
    for (const [x, y, w, c] of bld) {
      g.fillStyle = c; g.fillRect(x, y, w, 182 - y);
      g.fillStyle = 'rgba(0,0,0,0.07)'; g.fillRect(x + w - 6, y, 6, 182 - y);
      g.fillStyle = '#7F98AE';
      for (let yy = y + 12; yy < 160; yy += 20) for (let xx = x + 9; xx + 10 <= x + w - 9; xx += 18) g.fillRect(xx, yy, 10, 11);
    }
    g.fillStyle = '#9C3D2E'; g.fillRect(352, 162, 70, 8); g.fillStyle = '#2F6B5A'; g.fillRect(40, 162, 58, 8);
    for (const tx of [96, 300, 470, 606]) {
      g.fillStyle = '#6B4F35'; g.fillRect(tx - 2, 150, 4, 32);
      g.fillStyle = '#5E8F4E'; g.beginPath(); g.arc(tx, 146, 15, 0, 7); g.fill();
      g.fillStyle = '#6FA05C'; g.beginPath(); g.arc(tx - 6, 140, 9, 0, 7); g.fill();
    }
    g.fillStyle = '#D3CDC1'; g.fillRect(0, 182, 640, 18); g.fillStyle = '#A8A296'; g.fillRect(0, 199, 640, 3);
    g.fillStyle = '#5A5F66'; g.fillRect(0, 202, 640, 126);
    g.fillStyle = '#E8E2D0'; for (let x = 8; x < 640; x += 56) g.fillRect(x, 263, 30, 3);
    g.fillStyle = 'rgba(232,226,208,0.85)'; for (let y = 206; y < 326; y += 14) g.fillRect(566, y, 48, 7);
    g.fillStyle = '#CBC5B9'; g.fillRect(0, 328, 640, 32); g.fillStyle = '#A8A296'; g.fillRect(0, 328, 640, 3);
    g.fillStyle = '#3A3F45'; g.fillRect(540, 96, 4, 86); g.fillRect(540, 96, 22, 3);
    g.fillStyle = '#2B2F34'; g.fillRect(556, 99, 12, 30);
    g.fillStyle = '#C62F25'; g.beginPath(); g.arc(562, 106, 3.4, 0, 7); g.fill();
    g.fillStyle = '#6B6F75'; g.beginPath(); g.arc(562, 115, 3.4, 0, 7); g.fill(); g.beginPath(); g.arc(562, 124, 3.4, 0, 7); g.fill();
  }
  function car(g, x, y, body, len, dir) {
    len = len || 92;
    g.fillStyle = 'rgba(0,0,0,0.25)'; g.fillRect(x + 4, y + 36, len - 8, 5);
    g.fillStyle = body; rr(g, x, y + 12, len, 22, 5); g.fill(); rr(g, x + len * 0.2, y, len * 0.55, 16, 5); g.fill();
    g.fillStyle = '#A9C6DA'; rr(g, x + len * 0.25, y + 3, len * 0.21, 10, 2); g.fill(); rr(g, x + len * 0.49, y + 3, len * 0.22, 10, 2); g.fill();
    g.fillStyle = '#1F2226'; g.beginPath(); g.arc(x + len * 0.22, y + 34, 6, 0, 7); g.fill(); g.beginPath(); g.arc(x + len * 0.78, y + 34, 6, 0, 7); g.fill();
    g.fillStyle = '#9AA0A6'; g.beginPath(); g.arc(x + len * 0.22, y + 34, 2.4, 0, 7); g.fill(); g.beginPath(); g.arc(x + len * 0.78, y + 34, 2.4, 0, 7); g.fill();
    g.fillStyle = '#F4D35E'; g.fillRect(dir < 0 ? x : x + len - 4, y + 16, 4, 5);
  }
  function bus(g, x, y) {
    const Lb = 220;
    g.fillStyle = 'rgba(0,0,0,0.28)'; g.fillRect(x + 6, y + 122, Lb - 12, 7);
    g.fillStyle = '#EEECE6'; rr(g, x, y, Lb, 122, 8); g.fill();
    g.fillStyle = '#2F5DA8'; g.fillRect(x, y + 80, Lb, 8);
    g.fillStyle = '#7A99B3'; for (let k = 0; k < 7; k++) { rr(g, x + 14 + k * 29, y + 14, 23, 34, 3); g.fill(); }
    g.fillStyle = '#4B5560'; rr(g, x + 6, y + 56, 16, 52, 2); g.fill();
    g.fillStyle = '#1F2226'; for (const wx of [x + 40, x + 180]) { g.beginPath(); g.arc(wx, y + 122, 11, 0, 7); g.fill(); }
    g.fillStyle = '#F4D35E'; g.fillRect(x, y + 98, 5, 8);
  }
  function person(g, x, y) { g.fillStyle = '#3B4A6B'; g.fillRect(x - 3, y + 8, 6, 12); g.fillStyle = '#2B2F34'; g.fillRect(x - 3, y + 20, 2, 9); g.fillRect(x + 1, y + 20, 2, 9); g.fillStyle = '#C99C7A'; g.beginPath(); g.arc(x, y + 4, 4, 0, 7); g.fill(); }
  const carX = t => -40 + 64 * t, taxiX = t => -300 + 60 * t, busX = t => 700 - 70 * t;
  function drawDynamic(g, t) {
    person(g, 150 + 14 * t, 170);
    car(g, taxiX(t), 216, '#E3A813', 86, 1);
    car(g, carX(t), 214, '#C62F25', 92, 1);
    bus(g, busX(t), 196);
  }
  const BG = (() => { const c = document.createElement('canvas'); c.width = 640; c.height = 360; drawBackground(c.getContext('2d')); return c; })();
  function drawFrame(g, t) { g.drawImage(BG, 0, 0); drawDynamic(g, t); }
  function frameCanvas(t, s) {
    const c = document.createElement('canvas'); c.width = Math.round(640 * (s || 1)); c.height = Math.round(360 * (s || 1));
    const g = c.getContext('2d'); g.scale(c.width / 640, c.height / 360); drawFrame(g, t); return c;
  }
  function tx2d(c, crisp) { const t = new T.CanvasTexture(c); t.anisotropy = maxAniso; if (crisp) t.magFilter = T.NearestFilter; return t; }
  function card(w, h, texture, p, edge, rotX) {
    const g = new T.Group();
    g.add(new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ map: texture, side: T.DoubleSide })));
    const e = new T.LineSegments(new T.EdgesGeometry(new T.PlaneGeometry(w, h)), new T.LineBasicMaterial({ color: edge == null ? P.ink : edge }));
    g.add(e); g.userData.edgeMat = e.material; g.userData.baseEdge = e.material.color.getHex();
    if (rotX) g.rotation.x = rotX;
    return put(g, p);
  }
  function hdr(step, text, p, size) { label(step + ' · ' + text, p.clone().add(V(0, 0.45, 0)), { size: (size || 0.5) * 0.82 }); }
  const small = (t, p, o) => label(t, p, Object.assign({ size: 0.26, mono: true, weight: 600, color: TXT2, small: true }, o || {}));
  function tagRow(list, p) { list.forEach((c, i) => chip(c[1], p.clone().add(V(0, 0.5 - i * 0.33, 0)), c[0], 0.2)); }

  /* ---------------------------------------------------------------- real preprocessing of the two frames of slice 4 */
  function keys(s) { const a = -0.5; s = Math.abs(s); if (s <= 1) return (a + 2) * s * s * s - (a + 3) * s * s + 1; if (s < 2) return a * s * s * s - 5 * a * s * s + 8 * a * s - 4 * a; return 0; }
  function aaWeights(inS, outS) {             // torch _upsample_bicubic2d_aa weights (support 2 when upsampling)
    const sc = inS / outS, out = [];
    for (let i = 0; i < outS; i++) {
      const c = sc * (i + 0.5);
      const x0 = Math.max(Math.floor(c - 2 + 0.5), 0), x1 = Math.min(Math.floor(c + 2 + 0.5), inS);
      const w = []; let tot = 0;
      for (let m = x0; m < x1; m++) { const v = keys(m - c + 0.5); w.push(v); tot += v; }
      out.push({ x0, w: w.map(v => v / tot), u: c - 0.5 });
    }
    return out;
  }
  const WX = aaWeights(640, 644), WY = aaWeights(360, 364);
  const rhe = s => { let r = Math.round(s); if (Math.abs(s - Math.trunc(s)) === 0.5 && r % 2) r -= 1; return r; };
  function resizeRGB(img) {                   // img: RGBA 640x360 -> Uint8 RGB 644x364 (round half-even, clip 0..255)
    const w0 = 640, h0 = 360, w1 = 644, h1 = 364;
    const tmp = new Float32Array(h0 * w1 * 3);
    for (let y = 0; y < h0; y++) for (let i = 0; i < w1; i++) {
      const { x0, w } = WX[i]; let r = 0, gg = 0, b = 0;
      for (let k = 0; k < w.length; k++) { const o = (y * w0 + x0 + k) * 4; r += w[k] * img[o]; gg += w[k] * img[o + 1]; b += w[k] * img[o + 2]; }
      const q = (y * w1 + i) * 3; tmp[q] = r; tmp[q + 1] = gg; tmp[q + 2] = b;
    }
    const out = new Uint8Array(h1 * w1 * 3);
    for (let j = 0; j < h1; j++) { const { x0, w } = WY[j]; for (let i = 0; i < w1; i++) for (let ch = 0; ch < 3; ch++) { let s = 0; for (let k = 0; k < w.length; k++) s += w[k] * tmp[((x0 + k) * w1 + i) * 3 + ch]; out[(j * w1 + i) * 3 + ch] = Math.min(255, Math.max(0, rhe(s))); } }
    return out;
  }
  const F8 = frameCanvas(TS[8]), F9 = frameCanvas(TS[9]);
  const raw8 = F8.getContext('2d').getImageData(0, 0, 640, 360).data, raw9 = F9.getContext('2d').getImageData(0, 0, 640, 360).data;
  const RS = [resizeRGB(raw8), resizeRGB(raw9)];
  const norm = (v, c) => (v / 255 - MU[c]) / SD[c];
  const px = (fr, c, y, x) => RS[fr][(y * 644 + x) * 3 + c];
  function rgbCanvas(rs, tint) {
    const c = document.createElement('canvas'); c.width = 644; c.height = 364; const g = c.getContext('2d'); const im = g.createImageData(644, 364);
    for (let i = 0; i < 644 * 364; i++) {
      if (tint == null) { im.data[i * 4] = rs[i * 3]; im.data[i * 4 + 1] = rs[i * 3 + 1]; im.data[i * 4 + 2] = rs[i * 3 + 2]; }
      else { const v = rs[i * 3 + tint]; im.data[i * 4] = tint === 0 ? v : v * 0.22; im.data[i * 4 + 1] = tint === 1 ? v : v * 0.22; im.data[i * 4 + 2] = tint === 2 ? v : v * 0.22; }
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0); return c;
  }
  const R8 = rgbCanvas(RS[0]), R9 = rgbCanvas(RS[1]);
  // the 4 patches of our block: values in patchify order n = 392c + 196tau + 14y + x
  const PV = [0, 1, 2, 3].map(k => { const i = k >> 1, j = k & 1, p = CAR.p + i, q = CAR.q + j, v = new Float32Array(1176), raw = new Uint8Array(1176);
    for (let c = 0; c < 3; c++) for (let tau = 0; tau < 2; tau++) for (let y = 0; y < 14; y++) for (let x = 0; x < 14; x++) {
      const n = 392 * c + 196 * tau + 14 * y + x, r = px(tau, c, 14 * p + y, 14 * q + x); raw[n] = r; v[n] = norm(r, c);
    }
    return { p, q, v, raw, row: CAR.row0 + k };
  });
  const EXPX = { y: 232, x: 258 };            // an example pixel on the red car (resized coords)
  const exRaw = [0, 1, 2].map(c => px(0, c, EXPX.y, EXPX.x)), exNorm = exRaw.map((v, c) => norm(v, c));
  const LJ = 230, LI = 258;                   // the bicubic lens: output row 230, column 258

  /* ---------------------------------------------------------------- deck station helpers */
  const ZL = [];                              // zoom lines from the main line up to the deck
  function zoomLine() { /* removed: long links crossed every deck view; the two hand-off arrows stay */ }
  L.tickers.push(() => { const on = L.controls.target.y > 12; for (const l of ZL) l.visible = on; });
  function station(id, obj, info) { reg(id, obj, Object.assign({ deck: true }, info)); DECK.push(id); return obj; }

  /* ================================================================ P1 · raw clip: 300 frames, keep 20 */
  const X1 = -48, SPS = 3.2, tX = t => X1 + t * SPS;
  hdr('P1', 'Raw clip: 300 frames → keep 20 (2 per second)', V(tX(5), YD + 3.55, 0));
  tagRow([['t', 'TIME ÷15 · 280 frames dropped'], ['n', 'SPACE · unchanged 640×360']], V(tX(5), YD + 3.0, 0));
  const sliv = new T.InstancedMesh(new T.BoxGeometry(0.05, 0.7, 0.05), new T.MeshLambertMaterial({ color: 0xffffff }), N);
  { const d = new T.Object3D(), col = new T.Color();
    for (let f = 0; f < N; f++) { d.position.set(tX(f / FPS), YD + 0.35, 0); d.updateMatrix(); sliv.setMatrixAt(f, d.matrix); col.set(IDX.includes(f) ? P.acc : (dark ? 0x4A505A : 0xC3C7CE)); sliv.setColorAt(f, col); }
    sliv.instanceColor.needsUpdate = true; scene.add(sliv); }
  const thumbs = new T.Group();
  const thumbTex = TS.map(t => tx2d(frameCanvas(t)));
  TS.forEach((t, k) => {
    const m = new T.Mesh(new T.PlaneGeometry(1.5, 0.84), new T.MeshBasicMaterial({ map: thumbTex[k], side: T.DoubleSide })); m.position.set(tX(t), YD + 1.55, 0); thumbs.add(m);
    const e = new T.LineSegments(new T.EdgesGeometry(new T.PlaneGeometry(1.5, 0.84)), new T.LineBasicMaterial({ color: k === 8 || k === 9 ? P.acc : P.ink })); e.position.copy(m.position); thumbs.add(e);
    line([V(tX(t), YD + 0.72, 0), V(tX(t), YD + 1.12, 0)], P.acc);
    small(String(IDX[k]), V(tX(t), YD + 2.12, 0), { size: 0.22, color: k === 8 || k === 9 ? ACC : TXT2 });
    if (k % 2 === 0) small('slice ' + (k / 2), V((tX(t) + tX(TS[k + 1])) / 2, YD + 2.45, 0), { size: 0.22, color: k === 8 ? ACC : TXT2 });
  });
  scene.add(thumbs);
  for (let s = 0; s <= 10; s++) small(s + ' s', V(tX(s), YD - 0.18, 0), { size: 0.22 });
  small('source frame index of each kept frame ↑', V(tX(10) + 3.2, YD + 2.12, 0), { size: 0.22 });
  // x-t slice: row 233 of all 300 frames
  const rib = document.createElement('canvas'); rib.width = 600; rib.height = 640;
  { const g = rib.getContext('2d'), fc = document.createElement('canvas'); fc.width = 640; fc.height = 360; const fg = fc.getContext('2d', { willReadFrequently: true });
    const col = g.createImageData(2, 640);
    for (let f = 0; f < N; f++) {
      drawFrame(fg, f / FPS); const row = fg.getImageData(0, 233, 640, 1).data;
      for (let x = 0; x < 640; x++) for (let k = 0; k < 2; k++) { const o = (x * 2 + k) * 4; col.data[o] = row[x * 4]; col.data[o + 1] = row[x * 4 + 1]; col.data[o + 2] = row[x * 4 + 2]; col.data[o + 3] = 255; }
      g.putImageData(col, 2 * f, 0);
    } }
  const ribbon = card(10 * SPS, 3.2, tx2d(rib), V(tX(5), YD - 0.75, 2.2), P.ink, -Math.PI / 2);
  TS.forEach(t => line([V(tX(t), YD - 0.72, 0.6), V(tX(t), YD - 0.72, 3.8)], P.acc));
  small('one pixel row (y = 233) of all 300 frames, time →', V(tX(5), YD - 0.62, 4.25), { size: 0.26, color: TXT });
  small('x = 0', V(tX(0) - 0.7, YD - 0.7, 0.65), { size: 0.22 }); small('x = 640', V(tX(0) - 0.8, YD - 0.7, 3.75), { size: 0.22 });
  station('p1', thumbs, {
    kick: 'DECK · P1 · qwen-vl-utils fetch_video', title: 'Raw clip: 300 frames → keep 20', span: 36, look: V(0, -0.4, 0.6),
    text: 'The video arrives as 300 frames: 10 s × 30 fps, 640×360 pixels, 3 colours, 207,360,000 numbers. Before anything learned happens, the reader keeps 20 evenly spaced frames (2 per second) and drops the other 280. The bright slivers are the kept frames; above them are the actual frames of this clip. Kept frames are grouped in pairs: each pair becomes one "slice" later.',
    ch: { s: ['none', 'untouched here', 'every kept frame still has all 640×360 pixels'], t: ['comp', '÷15 by dropping frames', '280 of 300 frames never reach the model; anything shorter than about 0.5 s can fall between two kept frames'], v: ['none', 'no text yet', ''] },
    dl: [['frames in', '300 (indices 0–299)'], ['frames kept', IDX.join(', ')], ['sample fps', '20 / 300 × 30 = 2.0'], ['gap', '15 or 16 source frames ≈ 0.5 s'], ['pairs (slices)', '10: (0,16), (31,47), … (283,299)']],
    math: [
      { name: 'Frame count rule (smart_nframes)', tex: String.raw`\begin{aligned} n &= 2\left\lfloor \tfrac12\min\!\Big(\max\!\big(\tfrac{N}{F}\,f,\;4\big),\;M\Big)\right\rfloor\\ M &= 2\left\lfloor \tfrac{\min(768,\,N)}{2}\right\rfloor\end{aligned}`,
        where: [['N', 'frames in the file (300)'], ['F', 'frames per second of the file (30)'], ['f', 'target sampling rate (2 fps)'], ['M', 'largest even count allowed (300)']], exTag: 'COMPUTED', ex: String.raw`n = 2\left\lfloor \tfrac12\min(\max(\tfrac{300}{30}\cdot 2,\,4),\,300)\right\rfloor = 20` },
      { name: 'Which frames are kept (torch.linspace, then round)', tex: String.raw`i_k = \operatorname{round}\!\Big(k\,\frac{N-1}{n-1}\Big),\qquad k = 0,1,\dots,n-1`,
        where: [['i_k', 'source index of kept frame k'], ['\\operatorname{round}', 'round half to even']], exTag: 'COMPUTED', ex: String.raw`i_1=\operatorname{round}(15.74)=16,\;\; i_8=\operatorname{round}(125.89)=126,\;\; i_9=\operatorname{round}(141.63)=142,\;\; i_{19}=299` },
      { name: 'Time of each kept frame', tex: String.raw`t_k = \frac{i_k}{F}`, where: [], exTag: 'COMPUTED', ex: String.raw`t_8 = \tfrac{126}{30} = 4.20\text{ s},\qquad t_9 = \tfrac{142}{30} \approx 4.73\text{ s}` }
    ],
    tags: ['FROM CODE qwen-vl-utils 0.0.14 smart_nframes + linspace', 'ILLUSTRATIVE clip drawn by this page', 'COMPUTED']
  });
  reg('p1_rib', ribbon, { deck: true, kick: 'DECK · P1 · what sampling loses', title: 'One pixel row through time (an x–t slice)', span: 34,
    text: 'Each column of this strip is pixel row 233 of one source frame, in time order from 0 to 10 s; across the strip is the image\'s x axis. A moving object draws a diagonal: the red car is the rising band, the bus the falling one, and the car disappears behind the bus between about 5.2 s and 6.9 s. The 20 accent lines are the moments the model gets to see. Everything between them is gone before the vision encoder starts.',
    ch: { s: ['none', 'one row only', 'this strip is a view for you, not a model step'], t: ['comp', 'samples every 0.5 s', 'events between accent lines are invisible to the model'], v: ['none', '', ''] },
    math: [{ name: 'Speed in pixels per kept-frame gap (this clip)', tex: String.raw`\Delta x = v\,(t_{k+1}-t_k)`, where: [['v', 'red car speed: 64 px/s'], ['t_{k+1}-t_k', '0.50 or 0.53 s']], exTag: 'COMPUTED', ex: String.raw`\Delta x = 64\cdot\tfrac{16}{30} \approx 34\ \text{px} \approx 2.4 \text{ patches between the two frames of a slice}` }],
    tags: ['ILLUSTRATIVE clip', 'COMPUTED'] });
  DECK.push('p1_rib');
  zoomLine(V(0.4, 1.4, 0.4), V(tX(5), YD - 1.3, 0));

  /* ================================================================ P2 · resize to multiples of 28 */
  const X2 = -10;
  hdr('P2', 'Resize: 640×360 → 644×364 (multiples of 28)', V(X2 + 3.2, YD + 3.55, 0));
  tagRow([['s', 'SPACE · resample ×1.017 (bicubic)'], ['n', 'TIME · unchanged']], V(X2 + 3.2, YD + 3.0, 0));
  const orig = card(4.8, 2.7, tx2d(F8), V(X2, YD + 1.25, 0));
  small('frame 8 as filmed · 640×360', V(X2, YD - 0.38, 0), { size: 0.23 });
  const gridC = document.createElement('canvas'); gridC.width = 1288; gridC.height = 728;
  { const g = gridC.getContext('2d'); g.imageSmoothingEnabled = false; g.drawImage(R8, 0, 0, 1288, 728);
    g.strokeStyle = 'rgba(255,255,255,0.75)'; g.lineWidth = 2;
    for (let x = 0; x <= 644; x += 28) { g.beginPath(); g.moveTo(x * 2, 0); g.lineTo(x * 2, 728); g.stroke(); }
    for (let y = 0; y <= 364; y += 28) { g.beginPath(); g.moveTo(0, y * 2); g.lineTo(1288, y * 2); g.stroke(); }
    g.strokeStyle = '#2456E0'; g.lineWidth = 6; g.strokeRect(2 * 28 * CAR.C, 2 * 28 * CAR.R, 56, 56); }
  const rsz = card(4.83, 2.73, tx2d(gridC), V(X2 + 5.5, YD + 1.25, 0), P.acc);
  small('resized 644×364 · 28-px grid', V(X2 + 5.5, YD - 0.38, 0), { size: 0.23 });
  // the bicubic lens: 4x4 source pixels feeding output pixel (row 230, col 258)
  const lensC = document.createElement('canvas'); lensC.width = 520; lensC.height = 560;
  const LWY = WY[LJ], LWX = WX[LI];
  { const g = lensC.getContext('2d'); g.fillStyle = dark ? '#1B1E23' : '#FFFFFF'; g.fillRect(0, 0, 520, 560);
    const cs = 110, ox = 40, oy = 40;
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) {
      const sy = LWY.x0 + a, sx = LWX.x0 + b, o = (sy * 640 + sx) * 4;
      g.fillStyle = `rgb(${raw8[o]},${raw8[o + 1]},${raw8[o + 2]})`; g.fillRect(ox + b * cs, oy + a * cs, cs - 6, cs - 6);
      const w = LWY.w[a] * LWX.w[b]; g.fillStyle = Math.max(raw8[o], raw8[o + 1], raw8[o + 2]) > 140 ? '#15181D' : '#FFFFFF';
      g.font = '600 26px "JetBrains Mono",monospace'; g.textAlign = 'center'; g.fillText(w.toFixed(3), ox + b * cs + cs / 2 - 3, oy + a * cs + cs / 2 + 8);
    }
    g.fillStyle = dark ? '#ECEDEF' : '#15181D'; g.font = '700 26px Inter,sans-serif'; g.textAlign = 'left';
    const o2 = (LJ * 644 + LI) * 3; g.fillText(`→ output (${LJ}, ${LI}) = (${RS[0][o2]}, ${RS[0][o2 + 1]}, ${RS[0][o2 + 2]})`, 20, 520); }
  const lens = card(2.25, 2.42, tx2d(lensC), V(X2 + 10.0, YD + 1.25, 0));
  small('bicubic: 16 px → 1', V(X2 + 10.0, YD - 0.38, 0), { size: 0.23 });
  station('p2', rsz, {
    kick: 'DECK · P2 · qwen-vl-utils smart_resize + torch bicubic', title: 'Resize to multiples of 28: 640×360 → 644×364', span: 16, look: V(-0.6, 0, 0),
    text: 'Every kept frame is resampled so both sides are multiples of 28 px, because one future token will cover exactly 28×28 px. This clip is already inside the pixel budget, so it is only stretched by 4 px each way; a 1080p clip would be shrunk instead, and that shrinking is the first real spatial loss. The resampling is bicubic, not learned, and the result is rounded back to whole numbers 0–255. The white grid on the right frame is the 28-px lattice: 13 rows × 23 columns = 299 future tokens per slice. The accent square is the block we follow from here on.',
    ch: { s: ['comp', 'resampled ×1.017 here', 'grid becomes 364×644; large videos are shrunk to the budget at this step'], t: ['none', 'unchanged', 'all 20 kept frames are resized the same way'], v: ['none', '', ''] },
    dl: [['in', '20 × 360 × 640 × 3 (uint8)'], ['out', '20 × 364 × 644 × 3 (uint8, rounded)'], ['pixel budget per frame', '100,352 – 602,112'], ['this frame', '364 × 644 = 234,416 px']],
    math: [
      { name: 'smart_resize (qwen-vl-utils)', tex: String.raw`\begin{aligned} \tilde h &= 28\operatorname{round}\!\big(\tfrac{h}{28}\big),\qquad \tilde w = 28\operatorname{round}\!\big(\tfrac{w}{28}\big)\\ \text{if } \tilde h\tilde w > P_{\max}:\ \ \beta &=\sqrt{hw/P_{\max}}\\ \tilde h &= 28\big\lfloor h/(28\beta)\big\rfloor,\qquad \tilde w = 28\big\lfloor w/(28\beta)\big\rfloor\end{aligned}`,
        where: [['h,\\,w', 'frame size (360, 640)'], ['P_{\\min}', '128 · 28² = 100,352 px (below it the frame is enlarged with ⌈·⌉)'], ['P_{\\max}', 'max(min(768·28², 0.9·128000·28²·2/n), ⌊1.05·P_min⌋) = 602,112 for n = 20']], exTag: 'COMPUTED', ex: String.raw`\tilde h = 28\cdot\operatorname{round}(12.86) = 364,\quad \tilde w = 28\cdot\operatorname{round}(22.86) = 644,\quad 364\cdot644 = 234{,}416 \le P_{\max}` },
      { name: 'Bicubic resampling (PyTorch, antialias = True)', tex: String.raw`\begin{aligned} y_j &= \frac{\sum_{m} k(m-u_j)\,x_m}{\sum_{m} k(m-u_j)}\\ u_j &= \Big(j+\tfrac12\Big)\frac{H_{\mathrm{in}}}{H_{\mathrm{out}}}-\tfrac12\end{aligned}`,
        where: [['x_m', 'source pixels along one axis'], ['y_j', 'output pixel'], ['k', 'Keys cubic kernel, below']], exTag: 'COMPUTED (row 230)', ex: String.raw`u_{230} = 230.5\cdot\tfrac{360}{364} - 0.5 = ${f3(LWY.u)},\;\; w = (${LWY.w.map(f3).join(',\\;')})` },
      { name: 'Keys cubic kernel', tex: String.raw`k(s)=\begin{cases}(a{+}2)|s|^3-(a{+}3)|s|^2+1, & |s|\le 1\\ a|s|^3-5a|s|^2+8a|s|-4a, & 1<|s|<2\\ 0, & |s|\ge 2\end{cases}\qquad a=-\tfrac12`,
        where: [['a', '−0.5 in the antialiased path (the non-antialiased path uses −0.75)']], exTag: 'NOTE', ex: String.raw`\text{width first, then height; result rounded and clipped to }0\ldots255` }
    ],
    tags: ['FROM CODE qwen-vl-utils 0.0.14 smart_resize', 'CHECKED in torch 2.15: antialias bicubic a = −0.5, uint8 rounding', 'COMPUTED from this clip']
  });
  reg('p2_lens', lens, { deck: true, kick: 'DECK · P2 · bicubic lens', title: 'One output pixel = 16 weighted source pixels', span: 5,
    text: `Output pixel (row ${LJ}, column ${LI}) of frame 8 is a weighted sum of a 4×4 block of source pixels. The numbers are the weights (row weight × column weight); they add up to 1, and the outer ring is slightly negative, which sharpens edges. This is the only arithmetic between the camera and the patches.`,
    ch: { s: ['comp', 'local 4×4 blend', 'each output pixel mixes a 4×4 neighbourhood; nothing farther'], t: ['none', 'per frame', ''], v: ['none', '', ''] },
    math: [{ name: 'Separable 2D weight', tex: String.raw`w_{ab} = k_{\mathrm{row}}(a)\,k_{\mathrm{col}}(b),\qquad \sum_{a,b} w_{ab} = 1`, where: [], exTag: 'COMPUTED', ex: String.raw`k_{\mathrm{row}} = (${LWY.w.map(f3).join(',')}),\;\; k_{\mathrm{col}} = (${LWX.w.map(f3).join(',')})` }],
    tags: ['COMPUTED', 'CHECKED in torch'] });
  reg('p2_orig', orig, { deck: true, kick: 'DECK · P2', title: 'Frame 8 as it came out of the video', span: 6, text: 'Source frame 126 of 300 (t = 4.20 s), 640×360, before resizing. Compare with the resized frame next to it: the two look the same because this clip only needs 4 extra pixels each way.', ch: { s: ['none', '', ''], t: ['none', '', ''], v: ['none', '', ''] }, tags: ['ILLUSTRATIVE clip'] });
  DECK.push('p2_lens');
  zoomLine(V(5, 1.3, 0), V(X2 + 5.5, YD - 1.2, 0));

  /* ================================================================ P3 · normalize */
  const X3 = 5.4;
  hdr('P3', 'Normalize each colour (CLIP mean / std)', V(X3 + 1.2, YD + 3.55, 0));
  tagRow([['n', 'SPACE · TIME · per pixel only']], V(X3 + 1.2, YD + 3.0, 0));
  const chG = new T.Group();
  ['R', 'G', 'B'].forEach((nm, c) => { const m = card(2.9, 1.64, tx2d(rgbCanvas(RS[0], c)), V(X3 + c * 1.05, YD + 2.05 - c * 0.95, -c * 0.7)); scene.remove(m); chG.add(m); small(nm + '  μ ' + MU[c].toFixed(3) + '  σ ' + SD[c].toFixed(3), V(X3 + 4.55, YD + 2.05 - c * 0.95, -c * 0.7), { size: 0.2, color: TXT }); });
  scene.add(chG);
  station('p3', chG, {
    kick: 'DECK · P3 · video processor (rescale + normalize)', title: 'Normalize: divide by 255, then CLIP mean and std', span: 7,
    text: `Each colour channel is rescaled to 0–1 and standardised with the OpenAI CLIP statistics, so typical values land between about −1.8 and +2.1. Nothing is mixed across pixels, frames or channels: this is the same affine map for every pixel. Shown: the red, green and blue planes of frame 8. Example: the car pixel at (row ${EXPX.y}, column ${EXPX.x}) has raw (R, G, B) = (${exRaw.join(', ')}).`,
    ch: { s: ['none', 'per pixel', 'no pixel looks at any other pixel'], t: ['none', 'per frame', ''], v: ['none', '', ''] },
    dl: [['mean μ (R, G, B)', MU.map(v => v.toFixed(4)).join(', ')], ['std σ (R, G, B)', SD.map(v => v.toFixed(4)).join(', ')], ['example pixel', `(${exRaw.join(', ')}) → (${exNorm.map(v => v.toFixed(3)).join(', ')})`]],
    math: [{ name: 'Per-channel standardisation', tex: String.raw`\hat x_c = \frac{x_c/255-\mu_c}{\sigma_c},\qquad c\in\{R,G,B\}`, where: [['x_c', 'pixel value 0–255 after resizing'], ['\\mu_c,\\ \\sigma_c', 'OpenAI CLIP channel mean and std']], exTag: 'COMPUTED (car pixel)',
      ex: String.raw`\hat x_R = \frac{${exRaw[0]}/255-0.4815}{0.2686} = ${exNorm[0].toFixed(3)},\quad \hat x_G = ${exNorm[1].toFixed(3)},\quad \hat x_B = ${exNorm[2].toFixed(3)}` }],
    tags: ['FROM CODE transformers 5.24.1 (OPENAI_CLIP_MEAN / STD)', 'COMPUTED from this clip']
  });

  /* ================================================================ P4 · slices + patch grid */
  const X4 = 15.6;
  hdr('P4', 'Slices + 14-px patches', V(X4, YD + 4.15, 0));
  tagRow([['s', 'SPACE · cut 14×14 (no loss)'], ['t', 'TIME · pair 2 frames'], ['n', 'no learning yet']], V(X4, YD + 3.6, 0));
  const pgC = document.createElement('canvas'); pgC.width = 1288; pgC.height = 728;
  { const g = pgC.getContext('2d'); g.imageSmoothingEnabled = false; g.drawImage(R8, 0, 0, 1288, 728);
    g.strokeStyle = 'rgba(255,255,255,0.45)'; g.lineWidth = 1;
    for (let x = 0; x <= 644; x += 14) { g.beginPath(); g.moveTo(x * 2, 0); g.lineTo(x * 2, 728); g.stroke(); }
    for (let y = 0; y <= 364; y += 14) { g.beginPath(); g.moveTo(0, y * 2); g.lineTo(1288, y * 2); g.stroke(); }
    g.strokeStyle = 'rgba(255,255,255,0.9)'; g.lineWidth = 2.5;
    for (let x = 0; x <= 644; x += 28) { g.beginPath(); g.moveTo(x * 2, 0); g.lineTo(x * 2, 728); g.stroke(); }
    for (let y = 0; y <= 364; y += 28) { g.beginPath(); g.moveTo(0, y * 2); g.lineTo(1288, y * 2); g.stroke(); }
    g.strokeStyle = '#2456E0'; g.lineWidth = 6; g.strokeRect(56 * CAR.C, 56 * CAR.R, 56, 56);
    g.lineWidth = 2; g.beginPath(); g.moveTo(56 * CAR.C + 28, 56 * CAR.R); g.lineTo(56 * CAR.C + 28, 56 * CAR.R + 56); g.moveTo(56 * CAR.C, 56 * CAR.R + 28); g.lineTo(56 * CAR.C + 56, 56 * CAR.R + 28); g.stroke(); }
  const slab = new T.Group();
  { const back = card(4.83, 2.73, tx2d(R9), V(0, 0, -0.42), dark ? 0x8D939C : 0x7A808A); scene.remove(back); slab.add(back);
    const front = card(4.83, 2.73, tx2d(pgC), V(0, 0, 0), P.acc); scene.remove(front); slab.add(front); }
  put(slab, V(X4, YD + 1.3, 0));
  small('front: frame 8 · behind: frame 9', V(X4, YD - 0.42, 0), { size: 0.22 });
  // ten slice icons
  for (let s = 0; s < 10; s++) { const xs = X4 - 2.45 + s * 0.545;
    const b = card(0.46, 0.26, thumbTex[2 * s + 1], V(xs + 0.05, YD + 2.95, -0.06), s === 4 ? P.acc : P.ink); const f = card(0.46, 0.26, thumbTex[2 * s], V(xs, YD + 2.9, 0), s === 4 ? P.acc : P.ink); void b; void f; }
  station('p4', slab, {
    kick: 'DECK · P4 · video processor patchify', title: 'Pair frames into slices, cut 14×14 patches', span: 7.5,
    text: 'Frames go in pairs: slice s holds kept frames 2s and 2s + 1, so 20 frames become 10 slices (the small icons). Every slice is cut into 26 × 46 = 1,196 squares of 14 × 14 px (thin lines). The code orders the squares so that each 2×2 group (thick lines, 28 px) is stored together, because one 2×2 group will become one token. We follow the accent block: slice 4, block row 8, block column 9, on the red car. Both frames of the slice are cut on the same grid, so every patch is a little tube through time.',
    ch: { s: ['comp', 'cut into 14×14 squares', 'pure regrouping, no numbers change'], t: ['comp', 'pairs of frames', 'two frames 0.53 s apart now share every patch'], v: ['none', '', ''] },
    dl: [['grid_thw', '[10, 26, 46]'], ['patches', '10 × 26 × 46 = 11,960'], ['2×2 blocks per slice', '13 × 23 = 299'], ['our block', 'slice 4, patch rows 16–17, cols 18–19'], ['its frames', 'source 126 and 142']],
    math: [
      { name: 'Grid size', tex: String.raw`t' = \tfrac{n}{2} = 10,\qquad h' = \tfrac{\tilde h}{14} = 26,\qquad w' = \tfrac{\tilde w}{14} = 46`, where: [] },
      { name: 'Row of a patch in the pixel matrix', tex: String.raw`\begin{aligned} r &= 1196\,s + 4\,(23P + Q) + 2i + j\\ p &= 2P+i,\qquad q = 2Q+j\end{aligned}`,
        where: [['s', 'slice 0–9'], ['P,\\,Q', 'block row 0–12, block column 0–22'], ['i,\\,j', 'position inside the 2×2 block (0 or 1)']], exTag: 'COMPUTED (our block)', ex: String.raw`r = 1196\cdot4 + 4\,(23\cdot 8 + 9) + 0 = 5556,\ \ldots,\ 5559` }
    ],
    tags: ['FROM CODE transformers 5.24.1 patchify: view + permute(0,1,4,7,5,8,3,2,6,9)', 'COMPUTED']
  });
  zoomLine(V(8, 1.4, 0), V(X4, YD - 1.2, 0));

  /* ================================================================ P5 · one 2x2 block as numbers (voxels <-> rows) */
  const X5 = 21.4, RIBX = 26.6, RIBDX = 0.016;
  hdr('P5', 'One 2×2 block as numbers: 4 patches × 1,176', V(33.0, YD + 4.15, 0));
  tagRow([['s', 'SPACE · 14×14×3 → one row'], ['t', 'TIME · both frames in one row']], V(33.0, YD + 3.6, 0));
  const NV = 4 * 1176, vox = new T.InstancedMesh(new T.BoxGeometry(1, 1, 1), new T.MeshLambertMaterial({ color: 0xffffff }), NV);
  const VA = [], VB = [];                    // brick layout, row layout (position + scale)
  { const col = new T.Color();
    PV.forEach((pv, k) => { const i = k >> 1, j = k & 1;
      const bx = X5 + j * 1.32, by = YD + 2.45 - i * 1.32;
      for (let n = 0; n < 1176; n++) {
        const c = Math.floor(n / 392), tau = Math.floor((n % 392) / 196), y = Math.floor((n % 196) / 14), x = n % 14, lay = 2 * c + tau;
        VA.push([bx + x * 0.075, by - y * 0.075, -lay * 0.17, 0.062, 0.062, 0.062]);
        const v = pv.v[n], h = 0.012 + Math.abs(v) * 0.14;
        VB.push([RIBX + n * RIBDX, YD + 2.75 - k * 0.95 + v * 0.07, 0.4, 0.0125, h, 0.05]);
        const r = pv.raw[n] / 255; col.setRGB(c === 0 ? r : r * 0.2, c === 1 ? r : r * 0.2, c === 2 ? r : r * 0.2);
        vox.setColorAt(k * 1176 + n, col);
      } });
    vox.instanceColor.needsUpdate = true; }
  const dmy = new T.Object3D();
  let uNow = 0, uTo = 0;
  function layVox(u) {
    const e = u * u * (3 - 2 * u);
    for (let i = 0; i < NV; i++) { const a = VA[i], b = VB[i];
      dmy.position.set(a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e, a[2] + (b[2] - a[2]) * e);
      dmy.scale.set(a[3] + (b[3] - a[3]) * e, a[4] + (b[4] - a[4]) * e, a[5] + (b[5] - a[5]) * e); dmy.updateMatrix(); vox.setMatrixAt(i, dmy.matrix); }
    vox.instanceMatrix.needsUpdate = true; }
  layVox(0); scene.add(vox);
  L.tickers.push(dt => { if (uNow !== uTo) { uNow = uTo > uNow ? Math.min(uTo, uNow + dt * 0.6) : Math.max(uTo, uNow - dt * 0.6); layVox(uNow); } });
  small('each brick: 14 × 14 pixels × 6 layers\nlayers front → back: R·t0, R·t1, G·t0, G·t1, B·t0, B·t1', V(X5 + 1.2, YD - 0.45, 0), { size: 0.2, color: TXT });
  PV.forEach((pv, k) => { small(`row ${fmt(pv.row)}\npatch (${pv.p}, ${pv.q})`, V(RIBX - 1.05, YD + 2.75 - k * 0.95, 0.4), { size: 0.19, color: TXT }); line([V(RIBX, YD + 2.75 - k * 0.95, 0.4), V(RIBX + 1176 * RIBDX, YD + 2.75 - k * 0.95, 0.4)], dark ? 0x3A3F47 : 0xD8DBE0); });
  small('tap Unroll ▸ in the card: the bricks become these four rows', V(RIBX + 9.4, YD - 0.75, 0.4), { size: 0.21, color: ACC });
  ['R·t0  0–195', 'R·t1  196–391', 'G·t0  392–587', 'G·t1  588–783', 'B·t0  784–979', 'B·t1  980–1175'].forEach((nm, s) => {
    small(nm, V(RIBX + (s * 196 + 98) * RIBDX, YD + 3.25, 0.4), { size: 0.2 });
    if (s) line([V(RIBX + (s * 196 - 0.5) * RIBDX, YD + 3.1, 0.4), V(RIBX + (s * 196 - 0.5) * RIBDX, YD - 0.25, 0.4)], dark ? 0x5A606A : 0xC8CCD2);
  });
  station('p5', vox, {
    kick: 'DECK · P5 · the real numbers of our block', title: 'One 2×2 block as numbers: 4 patches × 1,176', span: 23, at: V(32.7, YD + 1.4, 0),
    acts: [['Unroll ▸', 'unroll']],
    onAct: (a, btn) => { uTo = uTo > 0.5 ? 0 : 1; if (btn) btn.textContent = uTo > 0.5 ? '◂ Fold back' : 'Unroll ▸'; },
    text: 'Each patch becomes one row of 1,176 numbers: 3 colours × 2 frames × 14 × 14. The order is colour first, then frame, then row, then column, so each brick\'s six layers (R t0, R t1, G t0, G t1, B t0, B t1) are exactly the six 196-number segments of its row. Tap Unroll to watch the four bricks become rows 5,556–5,559 (bar height = normalised value). These are the actual values of this clip after resizing and normalising. The car moved about 34 px between the two frames, so the t0 and t1 layers differ: that difference is all the motion this patch will ever carry.',
    ch: { s: ['comp', '14×14 px × 3 colours → one row', 'still no information lost: 1,176 numbers, just laid out in a line'], t: ['comp', 'both frames in the same row', 'the only place on the vision side where the two frames of a slice touch'], v: ['none', '', ''] },
    dl: [['rows', '5,556 – 5,559 of 11,960'], ['values (normalised)', `min ${Math.min(...PV.map(p => Math.min(...p.v))).toFixed(2)}, max ${Math.max(...PV.map(p => Math.max(...p.v))).toFixed(2)}`]],
    math: [
      { name: 'Flatten order inside a row (patchify)', tex: String.raw`\begin{aligned} n &= 392\,c + 196\,\tau + 14\,y + x\\ v_n &= \hat x_c\big(2s+\tau,\; 14p+y,\; 14q+x\big)\end{aligned}`,
        where: [['c', 'colour 0, 1, 2 (R, G, B)'], ['\\tau', 'frame inside the slice (0 or 1)'], ['y,\\,x', 'pixel inside the 14×14 patch'], ['p,\\,q', 'patch row and column']], exTag: 'COMPUTED', ex: String.raw`(G,\ t_1,\ y{=}3,\ x{=}5):\ n = 392 + 196 + 42 + 5 = 635,\quad v_{635} = ${PV[0].v[635].toFixed(3)}` },
      { name: 'Row length', tex: String.raw`3\times 2\times 14\times 14 = 1176`, where: [] }
    ],
    tags: ['FROM CODE patchify', 'COMPUTED from this clip']
  });

  /* ================================================================ P6 · pixel_values_videos 11,960 x 1,176 */
  const X6 = 48.2;
  hdr('P6', 'pixel_values_videos', V(X6, YD + 4.15, 0));
  tagRow([['n', 'same numbers, new order']], V(X6, YD + 3.6, 0));
  const mxC = document.createElement('canvas'); mxC.width = 240; mxC.height = 1200;
  { const g = mxC.getContext('2d');
    for (let s = 0; s < 10; s++) { g.fillStyle = s % 2 ? (dark ? '#26324A' : '#E1E8F7') : (dark ? '#1F2A3D' : '#EEF2FB'); g.fillRect(0, s * 120, 240, 120); }
    g.fillStyle = 'rgba(36,86,224,0.18)'; g.fillRect(0, 480, 240, 120);
    g.fillStyle = '#2456E0'; g.fillRect(0, Math.round(CAR.row0 / 11960 * 1200) - 2, 240, 5);
    g.font = '700 22px "JetBrains Mono",monospace'; g.fillStyle = dark ? '#B9BEC6' : '#4A505A';
    for (let s = 0; s < 10; s++) g.fillText('slice ' + s, 12, s * 120 + 66); }
  const mtx = card(1.25, 5.0, tx2d(mxC), V(X6, YD + 0.95, 0));
  small('11,960 rows', V(X6 - 1.15, YD + 0.95, 0), { size: 0.22 }); small('1,176 columns', V(X6, YD - 1.75, 0), { size: 0.22 });
  small('← our block\nrows 5,556–5,559', V(X6 + 1.85, YD + 3.45 - CAR.row0 / 11960 * 5.0, 0), { size: 0.2, color: ACC });
  station('p6', mtx, {
    kick: 'DECK · P6 · the tensor the model receives', title: 'pixel_values_videos: 11,960 × 1,176', span: 6,
    text: 'All 11,960 patch rows of the clip, stacked into one matrix: this, plus grid_thw = [10, 26, 46], is exactly what the processor hands to the model. Slices are bands of 1,196 rows; inside a band every 4 consecutive rows are one 2×2 block. The numbers are the resized, normalised video, just rearranged: 11,960 × 1,176 = 20 × 364 × 644 × 3.',
    ch: { s: ['none', 'reordered, not reduced', 'block-raster order inside each slice'], t: ['none', 'slices stacked', 'slice 0 first, slice 9 last'], v: ['none', '', ''] },
    dl: [['shape', '11,960 × 1,176 (+ grid_thw [10, 26, 46])'], ['numbers', '14,064,960 = 20 · 364 · 644 · 3'], ['dtype', 'float32 from the processor, cast to bf16 by the model']],
    math: [{ name: 'Nothing lost, nothing added', tex: String.raw`11960\times1176 = 14{,}064{,}960 = 20\times364\times644\times3`, where: [] }],
    tags: ['FROM CODE processor output', 'COMPUTED']
  });

  /* ================================================================ P7 · patch embedding = one matrix multiply per row */
  const X7 = 55.6;
  hdr('P7', 'Patch embedding  z = W v', V(X7, YD + 4.15, 0));
  tagRow([['t', 'TIME ÷2 · learned blend of 2 frames'], ['s', 'SPACE · 14×14 px → 1 vector']], V(X7, YD + 3.6, 0));
  function vecTex(vals, horiz) { const c = document.createElement('canvas'); c.width = horiz ? 1176 : 16; c.height = horiz ? 16 : vals.length; const g = c.getContext('2d');
    vals.forEach((v, i) => { const a = Math.max(-1, Math.min(1, v / 2)); g.fillStyle = a >= 0 ? `rgba(36,86,224,${(0.15 + 0.85 * a).toFixed(3)})` : `rgba(194,65,12,${(0.15 + 0.85 * -a).toFixed(3)})`; if (horiz) g.fillRect(i, 0, 1, 16); else g.fillRect(0, i, 16, 1); }); return tx2d(c); }
  let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const wC = document.createElement('canvas'); wC.width = 294; wC.height = 320;
  { const g = wC.getContext('2d'); const im = g.createImageData(294, 320);
    for (let y = 0; y < 320; y++) for (let x = 0; x < 294; x++) { const v = Math.sin(x * 0.21 + y * 0.13) * 0.5 + Math.sin(x * 0.047 - y * 0.31) * 0.3 + (rnd() - 0.5) * 0.6; const o = (y * 294 + x) * 4, a = Math.min(1, Math.abs(v)) * 0.5;
      if (v >= 0) { im.data[o] = 255 - 219 * a; im.data[o + 1] = 255 - 169 * a; im.data[o + 2] = 255 - 31 * a; } else { im.data[o] = 255 - 61 * a; im.data[o + 1] = 255 - 190 * a; im.data[o + 2] = 255 - 243 * a; } im.data[o + 3] = 255; }
    g.putImageData(im, 0, 0); g.strokeStyle = '#4A505A'; g.lineWidth = 2; for (let s = 1; s < 6; s++) { g.beginPath(); g.moveTo(s * 49, 0); g.lineTo(s * 49, 320); g.stroke(); } }
  const pe = new T.Group();
  { const vin = card(0.16, 3.4, vecTex(Array.from(PV[0].v)), V(-2.15, 0, 0)); scene.remove(vin); pe.add(vin);
    const Wm = card(3.3, 3.6, tx2d(wC), V(0, 0, 0)); scene.remove(Wm); pe.add(Wm);
    const zo = Array.from({ length: 1280 }, () => (rnd() - 0.5) * 3.2);
    const vout = card(0.16, 3.7, vecTex(zo), V(2.15, 0, 0), P.acc); scene.remove(vout); pe.add(vout); }
  put(pe, V(X7, YD + 1.2, 0));
  small('v: row 5,556\n1,176 numbers', V(X7 - 2.6, YD - 1.05, 0), { size: 0.2 }); small('W  1,280 × 1,176\n(illustrative values)', V(X7, YD - 1.05, 0), { size: 0.2 });
  small('z: 1,280', V(X7 + 2.6, YD - 1.05, 0), { size: 0.2 });
  ['R·t0', 'R·t1', 'G·t0', 'G·t1', 'B·t0', 'B·t1'].forEach((nm, s) => small(nm, V(X7 - 1.65 + (s + 0.5) * 0.55, YD + 3.1, 0), { size: 0.19 }));
  station('p7', pe, {
    kick: 'DECK · P7 · patch_embed (first learned step)', title: 'Patch embedding = one matrix multiply per row', span: 7,
    text: 'The Conv3d has a 2×14×14 kernel and the same stride, so it touches every row exactly once: it is a plain matrix product, 1,176 numbers in, 1,280 out, no bias. Split W into column blocks and the temporal compression is visible: one block reads frame t0, another reads frame t1, and the token is their sum, a learned blend. A feature whose two blocks have opposite signs measures change between the frames, which is how motion inside a slice can survive. The weight colours here are illustrative; the input column is row 5,556 of this clip.',
    ch: { s: ['comp', '14×14 px → 1 vector', 'one token per patch; 1,176 → 1,280 numbers, so nothing has to be lost yet'], t: ['comp', '÷2: two frames → one vector', 'a learned linear blend; it can keep the average, the difference, or both'], v: ['none', '', ''] },
    dl: [['in', '11,960 × 1,176'], ['out', '11,960 × 1,280'], ['params', '1,280 × 1,176 = 1,505,280 (no bias)']],
    math: [
      { name: 'Patch embedding as a matrix product', tex: String.raw`z = W\,v,\qquad W\in\mathbb{R}^{1280\times1176},\; v\in\mathbb{R}^{1176}`, where: [['v', 'one row of pixel_values_videos'], ['z', 'the patch\'s first 1,280-number vector']] },
      { name: 'The same product, split by colour and frame', tex: String.raw`\begin{aligned} z &= \sum_{c=0}^{2}\Big(W_{c,0}\,v_{c,0} + W_{c,1}\,v_{c,1}\Big)\\ W_{c,\tau}&\in\mathbb{R}^{1280\times196}\end{aligned}`,
        where: [['v_{c,\\tau}', 'the 196 numbers of colour c in frame τ'], ['W_{c,\\tau}', 'the matching 196 columns of W']], exTag: 'ILLUSTRATIVE reading', ex: String.raw`\text{if } W_{c,1}\approx -W_{c,0}:\quad z \approx W_{c,0}\,(v_{c,0}-v_{c,1}) \;\Rightarrow\; \text{a change (motion) detector}` }
    ],
    tags: ['FROM CODE Qwen2_5_VisionPatchEmbed (Conv3d, bias=False)', 'FROM CONFIG', 'ILLUSTRATIVE weights']
  });
  zoomLine(V(8, 1.4, 0), V(X7, YD - 1.2, 0));

  /* ================================================================ P8 · windows + 2D RoPE + reorder */
  const X8 = 63.0;
  hdr('P8', 'Windows · 2D RoPE · reorder', V(X8 + 2.2, YD + 4.15, 0));
  tagRow([['s', 'SPACE · mixes inside a window / slice'], ['t', 'TIME · never across slices']], V(X8 + 2.2, YD + 3.6, 0));
  function winIndex(H, Wd, ws) {             // replica of get_vision_window_index for one slice, in merge units
    const nh = Math.ceil(H / ws) + (H % ws === 0 ? 1 : 0), nw = Math.ceil(Wd / ws) + (Wd % ws === 0 ? 1 : 0), order = [], sizes = [], win = new Int32Array(H * Wd);
    for (let a = 0; a < nh; a++) for (let b = 0; b < nw; b++) { let cnt = 0;
      for (let r = a * ws; r < Math.min(H, a * ws + ws); r++) for (let c = b * ws; c < Math.min(Wd, b * ws + ws); c++) { order.push(r * Wd + c); win[r * Wd + c] = sizes.length; cnt++; }
      if (cnt) sizes.push(cnt * 4); }
    return { order, sizes, win };
  }
  const WI = winIndex(13, 23, 4), carNew = WI.order.indexOf(CAR.unit);
  const cuW = []; WI.sizes.reduce((a, s) => { cuW.push(a + s); return a + s; }, 0);
  const wmC = document.createElement('canvas'); wmC.width = 1380; wmC.height = 780;
  { const g = wmC.getContext('2d'), cs = 30, pal = dark ? ['#1F2A3D', '#2A2F3A', '#22303A', '#2E2A36'] : ['#E3EAF8', '#F4F1EA', '#E6F1EE', '#F2E9F1'];
    for (let p = 0; p < 26; p++) for (let q = 0; q < 46; q++) { const w = WI.win[(p >> 1) * 23 + (q >> 1)], wr = Math.floor(w / 6), wc = w % 6; g.fillStyle = pal[(wr + wc) % 2 + 2 * (wr % 2)]; g.fillRect(q * cs, p * cs, cs, cs); }
    g.strokeStyle = dark ? 'rgba(200,204,210,0.18)' : 'rgba(21,24,29,0.12)'; g.lineWidth = 1;
    for (let q = 0; q <= 46; q++) { g.beginPath(); g.moveTo(q * cs, 0); g.lineTo(q * cs, 780); g.stroke(); }
    for (let p = 0; p <= 26; p++) { g.beginPath(); g.moveTo(0, p * cs); g.lineTo(1380, p * cs); g.stroke(); }
    g.strokeStyle = dark ? '#D9DCE1' : '#15181D'; g.lineWidth = 4; g.font = '700 30px "JetBrains Mono",monospace'; g.textAlign = 'center'; g.fillStyle = dark ? '#B9BEC6' : '#4A505A';
    let w = 0; for (let a = 0; a < 4; a++) for (let b = 0; b < 6; b++) { const x0 = b * 8 * cs, y0 = a * 8 * cs, ww = Math.min(8, 46 - b * 8) * cs, hh = Math.min(8, 26 - a * 8) * cs; g.strokeRect(x0, y0, ww, hh); g.fillText(String(WI.sizes[w++]), x0 + ww / 2, y0 + hh / 2 + 10); }
    g.fillStyle = 'rgba(36,86,224,0.9)'; g.fillRect(CAR.q * cs, CAR.p * cs, 2 * cs, 2 * cs); }
  const wmap = card(4.6, 2.6, tx2d(wmC), V(X8, YD + 1.95, 0));
  small('one slice: 26 × 46 patches in 24 windows (number = patches in the window)', V(X8, YD + 0.42, 0), { size: 0.21 });
  // RoPE dials for our patch (row 16, column 18)
  const omg = k => Math.pow(10000, -k / 20);
  const dlC = document.createElement('canvas'); dlC.width = 1380; dlC.height = 330;
  { const g = dlC.getContext('2d'); g.fillStyle = dark ? '#1B1E23' : '#FFFFFF'; g.fillRect(0, 0, 1380, 330);
    g.font = '700 24px Inter,sans-serif'; g.fillStyle = dark ? '#ECEDEF' : '#15181D'; g.fillText('row dials  θ = 16·ωk', 10, 30); g.fillText('column dials  θ = 18·ωk', 10, 190);
    for (let row = 0; row < 2; row++) for (let k = 0; k < 20; k++) { const cx = 40 + k * 67, cy = 92 + row * 160, r = 26, th = (row ? CAR.q : CAR.p) * omg(k);
      g.strokeStyle = dark ? '#8D939C' : '#7A808A'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.stroke();
      g.strokeStyle = '#2456E0'; g.lineWidth = 4; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + r * Math.cos(-th), cy + r * Math.sin(-th)); g.stroke();
      g.fillStyle = dark ? '#B9BEC6' : '#4A505A'; g.font = '600 17px "JetBrains Mono",monospace'; g.textAlign = 'center'; g.fillText('k' + k, cx, cy + r + 22); g.textAlign = 'left'; } }
  const dials = card(4.6, 1.1, tx2d(dlC), V(X8, YD - 0.25, 0));
  // reorder strip
  const roC = document.createElement('canvas'); roC.width = 1196; roC.height = 200;
  { const g = roC.getContext('2d'); g.fillStyle = dark ? '#1B1E23' : '#FFFFFF'; g.fillRect(0, 0, 1196, 200);
    for (let u = 0; u < 299; u++) { const w = WI.win[u]; g.fillStyle = `hsl(${(w * 47) % 360},45%,${dark ? 40 : 78}%)`; g.fillRect(u * 4, 30, 4, 50); }
    WI.order.forEach((u, pos) => { const w = WI.win[u]; g.fillStyle = `hsl(${(w * 47) % 360},45%,${dark ? 40 : 78}%)`; g.fillRect(pos * 4, 130, 4, 50); });
    g.fillStyle = '#2456E0'; g.fillRect(CAR.unit * 4 - 1, 22, 6, 66); g.fillRect(carNew * 4 - 1, 122, 6, 66);
    g.strokeStyle = '#2456E0'; g.lineWidth = 3; g.beginPath(); g.moveTo(CAR.unit * 4 + 2, 82); g.lineTo(carNew * 4 + 2, 128); g.stroke();
    g.font = '700 20px Inter,sans-serif'; g.fillStyle = dark ? '#ECEDEF' : '#15181D'; g.fillText('raster order (299 blocks of a slice)', 6, 20); g.fillText('window order (what the 32 blocks see)', 6, 120); }
  const reo = card(4.6, 0.77, tx2d(roC), V(X8 + 5.2, YD + 1.25, 0));
  const p8 = new T.Group(); [wmap, dials].forEach(o => { scene.remove(o); p8.add(o); }); scene.add(p8);
  station('p8', p8, {
    kick: 'DECK · P8 · before block 0 of the vision encoder', title: 'What a patch can see: 24 windows, 2D RoPE, never another slice', span: 12, look: V(2.4, 0, 0),
    text: 'Each slice is tiled into 112×112 px windows (8×8 patches = 4×4 blocks): 24 windows, 15 full (64 patches), 3 cut at the right edge (48), 5 at the bottom (16) and 1 corner (12). In 28 of the 32 blocks a patch attends only inside its window; in blocks 7, 15, 23 and 31 it attends to its whole slice. Nothing ever crosses into another slice: the code restarts attention at every slice boundary. Position enters as rotation. Each 80-number attention head is 40 dials: 20 turn with the patch\'s row and 20 with its column (shown: our patch, row 16, column 18). Slow dials encode coarse position, fast dials fine position.',
    ch: { s: ['mix', 'mixes inside window or slice', 'attention moves information between patches; token count stays 11,960'], t: ['none', 'never across slices', 'cu_seqlens = [0, 1196, 2392, …, 11960] in full blocks; windows never span two slices either'], v: ['none', 'no text', 'the vision encoder never sees the prompt'] },
    dl: [['windows per slice', '24 (all 10 slices: 240)'], ['window sizes', '15 × 64, 3 × 48, 5 × 16, 1 × 12'], ['cu_window_seqlens, slice 0', '0, ' + cuW.slice(0, 7).join(', ') + ', …, 1196'], ['our block', `window ${WI.win[CAR.unit]}, moved from block ${CAR.unit} to ${carNew} (patches ${4 * carNew}–${4 * carNew + 3})`]],
    math: [
      { name: 'Window attention (one head)', tex: String.raw`o_i = \sum_{j\in\mathcal W(i)} \operatorname{softmax}_j\!\Big(\frac{q_i\cdot k_j}{\sqrt{80}}\Big)\,v_j`,
        where: [['\\mathcal W(i)', 'the window of patch i (≤ 64 patches), or its whole slice (1,196) in blocks 7, 15, 23, 31']] },
      { name: 'Scores computed per slice', tex: String.raw`\begin{aligned} \textstyle\sum_{w}|w|^2 &= 15\cdot64^2+3\cdot48^2+5\cdot16^2+12^2 = 69{,}776\\ 1196^2 &= 1{,}430{,}416\ \ \text{(whole slice)}\end{aligned}`, where: [], exTag: 'COMPUTED', ex: String.raw`\tfrac{1{,}430{,}416}{69{,}776}\approx 20.5\times\ \text{cheaper per window block}` },
      { name: '2D RoPE in the vision encoder', tex: String.raw`\begin{aligned} \omega_k &= 10000^{-k/20},\qquad k=0,\dots,19\\ \begin{pmatrix}x'_d\\ x'_{d+40}\end{pmatrix} &= \begin{pmatrix}\cos\theta_d & -\sin\theta_d\\ \sin\theta_d & \cos\theta_d\end{pmatrix}\begin{pmatrix}x_d\\ x_{d+40}\end{pmatrix}\\ \theta_d &=\begin{cases}p\,\omega_d & 0\le d<20\\ q\,\omega_{d-20} & 20\le d<40\end{cases}\end{aligned}`,
        where: [['p,\\,q', 'patch row and column (time is not used: slices never meet)'], ['x_d', 'one of the 80 numbers of a query or key head']], exTag: 'COMPUTED (our patch)', ex: String.raw`\theta_0 = 16\cdot 1 = 16\ \text{rad},\quad \theta_{19} = 16\cdot 10000^{-19/20} \approx ${(16 * omg(19)).toFixed(4)}\ \text{rad},\quad \theta_{20} = 18\ \text{rad}` },
      { name: 'Why rotation gives relative position', tex: String.raw`\big\langle R(\theta_i)\,q,\; R(\theta_j)\,k\big\rangle = \big\langle q,\; R(\theta_j-\theta_i)\,k\big\rangle`, where: [['R(\\theta)', 'a rotation; rotations compose by adding angles']], exTag: 'MEANING', ex: String.raw`\text{the score depends only on }(\Delta p,\ \Delta q)\text{, not on where the pair sits}` }
    ],
    tags: ['FROM CODE get_vision_window_index, cu_seqlens', 'FROM CONFIG window 112, fullatt 7/15/23/31, theta 10,000', 'COMPUTED']
  });
  reg('p8_reorder', reo, { deck: true, kick: 'DECK · P8 · window_index', title: 'Re-ordering so each window is contiguous', span: 6,
    text: `Before block 0 the 1,196 patches of each slice are re-ordered (in groups of 4, one 2×2 block at a time) so the patches of each window sit next to each other; attention kernels then work on contiguous chunks. Our block moves from position ${CAR.unit} to ${carNew} in its slice. After block 31 the merger works in this order and reverse_indices puts its 299 outputs back into raster order.`,
    ch: { s: ['none', 'order only', 'the same 1,196 vectors, permuted'], t: ['none', '', ''], v: ['none', '', ''] },
    math: [{ name: 'Window order and its inverse', tex: String.raw`\tilde X = X_{[\pi]},\qquad Y = \operatorname{merger}(\tilde X)_{[\pi^{-1}]}`, where: [['\\pi', 'window_index (per 2×2 block)'], ['\\pi^{-1}', 'reverse_indices = argsort(π)']], exTag: 'COMPUTED', ex: String.raw`\pi^{-1}(${carNew}) = ${CAR.unit}` }],
    tags: ['FROM CODE permute_input_for_window_attn, reverse_indices', 'COMPUTED'] });
  DECK.push('p8_reorder');
  { arrow([V(X8 + 5.2, YD + 0.7, 0), V(X8 + 5.2, YD - 0.9, 0)], P.acc); small('next: 32 vision blocks\n(main line, far below)', V(X8 + 5.2, YD - 1.35, 0), { size: 0.22, color: ACC }); }

  /* ================================================================ B1 · merger output order */
  const XB1 = 73.4;
  hdr('B1', 'Merger output: 2,990 tokens, in order', V(XB1 + 1.2, YD + 4.15, 0));
  tagRow([['s', 'SPACE ÷4 · 2×2 blocks → 1 token'], ['v', 'width 2,048 = a word vector']], V(XB1 + 1.2, YD + 3.6, 0));
  const tgC = document.createElement('canvas'); tgC.width = 1380; tgC.height = 780;
  { const g = tgC.getContext('2d'), cs = 60; g.drawImage(R8, 0, 0, 1380, 780); g.fillStyle = dark ? 'rgba(18,20,23,0.55)' : 'rgba(255,255,255,0.55)'; g.fillRect(0, 0, 1380, 780);
    g.strokeStyle = dark ? 'rgba(220,224,230,0.5)' : 'rgba(21,24,29,0.35)'; g.lineWidth = 1.5;
    for (let c = 0; c <= 23; c++) { g.beginPath(); g.moveTo(c * cs, 0); g.lineTo(c * cs, 780); g.stroke(); }
    for (let r = 0; r <= 13; r++) { g.beginPath(); g.moveTo(0, r * cs); g.lineTo(1380, r * cs); g.stroke(); }
    g.font = '600 15px "JetBrains Mono",monospace'; g.textAlign = 'center'; g.fillStyle = dark ? '#ECEDEF' : '#15181D';
    for (let r = 0; r < 13; r++) for (let c = 0; c < 23; c++) g.fillText(String(CAR.s * 299 + r * 23 + c), c * cs + cs / 2, r * cs + cs / 2 + 5);
    g.strokeStyle = '#2456E0'; g.lineWidth = 6; g.strokeRect(CAR.C * cs, CAR.R * cs, cs, cs); }
  const tgrid = card(4.6, 2.6, tx2d(tgC), V(XB1, YD + 1.7, 0));
  for (let s = 0; s < 10; s++) { if (s === 4) continue; const pl = box(4.6, 2.6, 0.02, dark ? 0x1F2A3D : 0xEEF2FB, dark ? 0x3A3F47 : 0xC8CCD2); pl.position.set(XB1 + (s - 4) * 0.08, YD + 1.7 + Math.abs(s - 4) * 0.05, -Math.abs(s - 4) * 0.2 - 0.08); scene.add(pl); }
  const outM = new T.Group();
  { const oC = document.createElement('canvas'); oC.width = 60; oC.height = 1000; const g = oC.getContext('2d');
    for (let s = 0; s < 10; s++) { g.fillStyle = s % 2 ? (dark ? '#26324A' : '#E1E8F7') : (dark ? '#1F2A3D' : '#EEF2FB'); g.fillRect(0, s * 100, 60, 100); }
    g.fillStyle = '#2456E0'; g.fillRect(0, Math.round(CAR.tok / 2990 * 1000) - 2, 60, 5);
    const c2 = card(0.5, 4.2, tx2d(oC), V(XB1 + 3.1, YD + 1.2, 0)); scene.remove(c2); outM.add(c2); }
  scene.add(outM);
  small('2,990 × 2,048', V(XB1 + 3.1, YD - 1.15, 0), { size: 0.22 });
  small('slice 4 · token = 299·s + 23·row + col', V(XB1, YD + 0.2, 0), { size: 0.22 });
  small('← token 1,389', V(XB1 + 4.05, YD + 3.3 - CAR.tok / 2990 * 4.2, 0), { size: 0.22, color: ACC });
  station('b1', tgrid, {
    kick: 'DECK · B1 · merger + reverse_indices', title: 'Merger output: 2,990 video tokens in slice-major, raster order', span: 8, look: V(1.2, 0, 0),
    text: 'After block 31, the merger takes every 2×2 block (4 × 1,280 numbers, concatenated to 5,120), normalises, and runs a small MLP down to 2,048: one token per 28×28 px × 2 frames. reverse_indices then restores raster order, so the tokens come out slice by slice, row by row. The grid shows the 299 token numbers of slice 4 over its frame; our car block becomes token 1,389. The plates behind are the other nine slices.',
    ch: { s: ['comp', '÷4 tokens (2×2 → 1)', 'and 4 × 1,280 = 5,120 numbers → 2,048 per token (÷2.5): the first real information bottleneck'], t: ['none', 'slices stay separate', 'still no mixing between slices'], v: ['comp', 'now the width of a word vector', 'video tokens can sit in the same sequence as text, but nothing has been mixed yet'] },
    dl: [['in', '11,960 × 1,280 (window order)'], ['out', '2,990 × 2,048 (raster order)'], ['params', '36,708,608'], ['our token', '1,389 = slice 4, row 8, col 9']],
    math: [
      { name: 'Merger (PatchMerger)', tex: String.raw`\begin{aligned} m &= W_2\,\operatorname{GELU}\!\big(W_1\,[\bar z_1;\bar z_2;\bar z_3;\bar z_4] + b_1\big) + b_2\\ \bar z_k &= \operatorname{RMSNorm}(z_k)\end{aligned}`,
        where: [['z_1..z_4', 'the four 1,280-vectors of one 2×2 block after block 31'], ['W_1', '5,120 × 5,120'], ['W_2', '2,048 × 5,120']] },
      { name: 'Which token is which', tex: String.raw`m = 299\,s + 23\,R + C`, where: [['s,\\,R,\\,C', 'slice, block row, block column']], exTag: 'COMPUTED', ex: String.raw`m = 299\cdot4 + 23\cdot8 + 9 = 1389` }
    ],
    tags: ['FROM CODE Qwen2_5_VLPatchMerger, reverse_indices', 'COMPUTED']
  });
  zoomLine(V(L.MX, 1.6, 0), V(XB1, YD - 1.2, 0));

  /* ================================================================ B2 + B3 · chat template tokens and the embedding table */
  const XB2 = 81.2, TOK = window.PROMPT_TOKENS || [], XT = XB2 + 16.2;
  hdr('B2', 'The prompt as token ids (exact Qwen2 tokenizer)', V(XB2 + 6.5, YD + 4.15, 0));
  hdr('B3', 'Embedding table: id → row', V(XT, YD + 5.15, 0), 0.46);
  tagRow([['v', 'TEXT · ids → 2,048-vectors'], ['n', 'no video here']], V(XB2 + 6.5, YD + 3.6, 0));
  const shown = s => s === '\n' ? '↵' : s.replace(/^ /, '·');
  const chipG = new T.Group(), chipPos = [];
  TOK.forEach(([id, s], i) => {
    const row = Math.floor(i / 12), col = i % 12, p = V(XB2 + col * 1.18, YD + 2.4 - row * 0.9, 0.6);
    const special = id >= 151643, vp = id === 151656;
    const sp = label(shown(s) + '\n' + id, p, { size: 0.24, mono: true, weight: 700, color: vp ? '#FFFFFF' : (special ? (dark ? '#9DB6FF' : '#2456E0') : TXT), bg: vp ? '#2456E0' : (dark ? '#22262C' : '#E9ECF0') });
    chipPos.push([p, id, s]); sp.userData.id = 'b2'; L.pick.push(sp);
  });
  const TBH = 5.0, tby = YD - 0.6;
  const table = put(box(1.6, TBH, 0.5, P.tab, P.ink), V(XT, tby + TBH / 2, 0));
  { const ids = [...new Set(TOK.map(t => t[0]))];
    ids.forEach(id => { const y = tby + (id + 0.5) / 151936 * TBH; line([V(XT - 0.8, y, 0.27), V(XT + 0.8, y, 0.27)], id === 151656 ? P.acc : (dark ? 0xD9DCE1 : 0x15181D)); });
    const show = [1803, 151656, 15667, 151644];
    show.forEach(id => { const cp = chipPos.find(c => c[1] === id); if (!cp) return; const y = tby + (id + 0.5) / 151936 * TBH;
      line([V(cp[0].x + 0.45, cp[0].y, 0.6), V(XT - 0.82, y, 0.27)], id === 151656 ? P.acc : (dark ? 0x8D939C : 0x7A808A));
      small((id === 151656 ? 'row 151656 · video_pad' : 'row ' + id + ' · ' + shown(cp[2])), V(XT + 2.35, y + (id === 151644 ? -0.22 : 0.02), 0.27), { size: 0.19, color: id === 151656 ? ACC : TXT2 }); }); }
  small('row 0', V(XT, tby - 0.25, 0), { size: 0.2 }); small('151,936 rows × 2,048', V(XT, tby + TBH + 0.25, 0), { size: 0.2 });
  station('b2', chipG, {
    kick: 'DECK · B2 · chat template + tokenizer', title: 'The prompt: 36 tokens before expansion', span: 15,
    text: 'The processor writes the conversation with Qwen\'s chat template and tokenizes it. These are the exact ids (Qwen2 byte-level BPE; · marks a leading space, ↵ a newline): 14 tokens of system prompt and user header, <|vision_start|>, one <|video_pad|> (accent), <|vision_end|>, then 19 tokens of question and assistant header. Before the model runs, the single <|video_pad|> is repeated 2,990 times, one per video token, so the sequence becomes 3,025 long.',
    ch: { s: ['none', '', ''], t: ['none', '', ''], v: ['comp', 'text only, ids', '28 distinct ids; every special token is exactly one id'] },
    dl: [['before the video', '14 tokens (+ <|vision_start|> 151652)'], ['placeholder', '<|video_pad|> 151656 × 2,990 after expansion'], ['after the video', '<|vision_end|> 151653 + 19 tokens'], ['" car"', 'id 1803'], ['"Hello, world!" check', '9707, 11, 1879, 0']],
    math: [{ name: 'Sequence length', tex: String.raw`N = 14 + 1 + 2990 + 1 + 19 = 3025`, where: [['2990', '= 10 slices × 13 × 23 tokens']] }],
    tags: ['FROM TOKENIZER Qwen2 vocab (llama.cpp ggml-vocab-qwen2.gguf, 46/46 reference tests pass)', 'FROM CONFIG special ids', 'FROM CODE processor expands <|video_pad|>']
  });
  // chipG has no meshes; give the station a pickable proxy and centre
  { const proxy = new T.Mesh(new T.PlaneGeometry(14, 3), new T.MeshBasicMaterial({ visible: false })); proxy.position.set(XB2 + 6.5, YD + 1.5, 0.55); chipG.add(proxy); scene.add(chipG); proxy.userData.id = 'b2'; L.pick.push(proxy); }
  station('b3', table, {
    kick: 'DECK · B3 · embed_tokens', title: 'What an embedding table is', span: 9, look: V(1.6, 0, 0),
    text: 'A plain learned matrix with one row per vocabulary entry: 151,936 rows × 2,048 numbers. A token id is only a row number, and "embedding" a token means copying that row. Nothing is computed from the characters: " car" (id 1803) gets whatever row training gave it, and similar words end up with similar rows only because training pushed them there. The same matrix, transposed, is the output head at the very end (tied weights): the next token is scored by a dot product with every row. The <|video_pad|> row is looked up like any other and then thrown away; video tokens have no row in this table at all, they come from the merger.',
    ch: { s: ['none', '', ''], t: ['none', '', ''], v: ['comp', 'ids → vectors in the shared 2,048 space', 'the same space the merger writes into, which is what lets the two kinds of token sit together'] },
    dl: [['shape', '151,936 × 2,048'], ['parameters', '311,164,928 (about 10% of the decoder)'], ['memory, bf16', '622 MB'], ['rows used by this prompt', '28 distinct ids'], ['also used as', 'LM head (tied), transposed']],
    math: [
      { name: 'Embedding lookup (= one-hot times the table)', tex: String.raw`e_i = E_{[\mathrm{id}_i]} = \mathbf 1_{\mathrm{id}_i}^{\top}E,\qquad E\in\mathbb R^{151936\times 2048}`, where: [['\\mathbf 1_{\\mathrm{id}}', 'a vector of 151,936 zeros with a single 1 at the id'], ['E_{[k]}', 'row k of the table']], exTag: 'EXAMPLE', ex: String.raw`e(\text{" car"}) = E_{[1803]}\in\mathbb R^{2048}` },
      { name: 'Tied output head (same E)', tex: String.raw`\begin{aligned} \ell &= E\;\operatorname{RMSNorm}(h_{\mathrm{last}})\in\mathbb R^{151936}\\ p &= \operatorname{softmax}(\ell)\end{aligned}`, where: [['h_{\\mathrm{last}}', 'last position after layer 36'], ['\\ell_k', 'score of token k = ⟨row k, ĥ⟩']], exTag: 'MEANING', ex: String.raw`\text{a token is likely next when its row points the same way as } \hat h` },
      { name: 'Size', tex: String.raw`151936\times2048 = 311{,}164{,}928\ \text{parameters} \;\times 2\ \text{bytes} \approx 622\ \text{MB}`, where: [] }
    ],
    tags: ['FROM CONFIG vocab 151,936, tie_word_embeddings', 'FROM CODE embed_tokens', 'COMPUTED']
  });
  

  /* ================================================================ B4 · splice: the input sequence */
  const XB4 = 104.0;
  hdr('B4', 'Splice: one sequence of 3,025 vectors', V(XB4 + 7, YD + 4.15, 0));
  tagRow([['v', 'side by side · not mixed yet']], V(XB4 + 7, YD + 3.6, 0));
  const segs = [['text', 14, 1.68, 'positions 0–13'], ['vs', 1, 0.28, '14'], ...Array.from({ length: 10 }, (_, s) => ['s' + s, 299, 1.0, `${15 + 299 * s}–${15 + 299 * s + 298}`]), ['ve', 1, 0.28, '3,005'], ['text', 19, 2.28, '3,006–3,024']];
  const seqG = new T.Group(); let sx = XB4;
  segs.forEach(([nm, n, w, rng], i) => {
    const vid = nm[0] === 's', fill = vid ? (Number(nm.slice(1)) === 4 ? (dark ? 0x2C3C5E : 0xD3DDF4) : (dark ? 0x1F2A3D : 0xEEF2FB)) : (nm === 'text' ? (dark ? 0x22262C : 0xFFFFFF) : (dark ? 0x3A3418 : 0xFFF3C4));
    const b = box(w - 0.04, 0.9, 0.5, fill, P.ink); b.position.set(sx + w / 2, YD + 1.7, 0); seqG.add(b);
    small(vid ? 'slice ' + nm.slice(1) : (nm === 'text' ? 'text' : nm === 'vs' ? '<vs>' : '<ve>'), V(sx + w / 2, YD + 2.42, 0), { size: 0.2, color: nm === 's4' ? ACC : TXT });
    small(rng, V(sx + w / 2, YD + 0.98, 0), { size: 0.17 });
    sx += w;
  });
  scene.add(seqG);
  const carSeqX = XB4 + 1.68 + 0.28 + 4 + CAR.unit / 299;
  line([V(carSeqX, YD + 1.25, 0.26), V(carSeqX, YD + 2.15, 0.26)], P.acc); small('position 1,404 = our car token', V(carSeqX, YD + 0.55, 0), { size: 0.21, color: ACC });
  small('text blocks widened about 25× so you can see them', V(XB4 + 7, YD + 0.15, 0), { size: 0.21 });
  station('b4', seqG, {
    kick: 'DECK · B4 · inputs_embeds.masked_scatter', title: 'Splice: one sequence of 3,025 vectors', span: 16, look: V(0, 0, 0),
    text: 'Text positions get rows from the table; the 2,990 <|video_pad|> positions (15 to 3,004) are overwritten, in order, with the merger\'s 2,990 vectors. Nothing is added or averaged: video and text vectors just sit side by side in one sequence of 3,025 × 2,048. From here on the decoder treats every position the same way. Our car token lands at position 1,404.',
    ch: { s: ['none', '', ''], t: ['none', 'slices in time order', 'slice 0 first, slice 9 last'], v: ['comp', 'side by side, not mixed', 'the first mixing happens inside decoder layer 1 (B6)'] },
    dl: [['shape', '3,025 × 2,048'], ['video positions', '15 – 3,004'], ['text positions', '0–14 and 3,005–3,024'], ['car token', '15 + 1,389 = 1,404']],
    math: [{ name: 'Masked scatter', tex: String.raw`\begin{aligned} X_{15+m} &= M_m\qquad (m = 0,\dots,2989)\\ X_i &= E_{[\mathrm{id}_i]}\qquad \text{otherwise}\end{aligned}`, where: [['M_m', 'merger output m'], ['X', 'the decoder input, 3,025 × 2,048']], exTag: 'COMPUTED', ex: String.raw`\text{car: } X_{1404} = M_{1389}` }],
    tags: ['FROM CODE get_placeholder_mask + masked_scatter', 'COMPUTED']
  });
  zoomLine(V(L.SX, 1.6, 0), V(XB4 + 7, YD - 1.2, 0));

  /* ================================================================ B5 · MRoPE positions as a 3D lattice */
  const XB5 = 125.0, SC = 0.26, O5 = V(XB5, YD - 0.4, -3.0);
  hdr('B5', 'MRoPE: every token gets (t, h, w)', V(XB5 + 2.5, YD + 6.6, 0));
  tagRow([['t', 'TIME · t = 15 + 2 per second'], ['s', 'SPACE · h = row, w = column']], V(XB5 + 2.5, YD + 6.05, 0));
  const lp = (t, h, w) => V(O5.x + (t - 15) * SC, O5.y + (h - 15) * SC, O5.z + (w - 15) * SC);
  const lat = new T.InstancedMesh(new T.BoxGeometry(0.075, 0.075, 0.075), new T.MeshLambertMaterial({ color: 0xffffff }), 2990);
  { const d = new T.Object3D(), col = new T.Color(); let k = 0;
    for (let s = 0; s < 10; s++) for (let r = 0; r < 13; r++) for (let c = 0; c < 23; c++) { const p = lp(15 + 2 * s, 15 + r, 15 + c); d.position.copy(p); d.scale.setScalar(k === CAR.tok ? 2.6 : 1); d.updateMatrix(); lat.setMatrixAt(k, d.matrix); col.set(k === CAR.tok ? P.acc : (s % 2 ? (dark ? 0x7A9DFF : 0x6F8FD8) : (dark ? 0x4A5A80 : 0xA9BCE6))); lat.setColorAt(k, col); k++; }
    lat.instanceColor.needsUpdate = true; scene.add(lat); }
  const txtPts = new T.InstancedMesh(new T.SphereGeometry(0.07, 10, 8), new T.MeshLambertMaterial({ color: dark ? 0xECEDEF : 0x15181D }), 35);
  { const d = new T.Object3D(); let k = 0; for (let p = 0; p < 58; p++) { if (p > 14 && p < 38) continue; d.position.copy(lp(p, p, p)); d.updateMatrix(); txtPts.setMatrixAt(k++, d.matrix); } scene.add(txtPts); }
  line([lp(0, 0, 0), lp(57, 57, 57)], dark ? 0x5A606A : 0xB4B9C1, true);
  arrow([lp(15, 15, 15).add(V(0, -0.0, 0)), lp(33, 15, 15).add(V(0.4, 0, 0))], dark ? 0x4FC7B4 : 0x0E7C6B);
  arrow([lp(15, 15, 15), lp(15, 27, 15).add(V(0, 0.4, 0))], P.acc); arrow([lp(15, 15, 15), lp(15, 15, 37).add(V(0, 0, 0.4))], P.acc);
  small('t (15 → 33, +2 per slice)', lp(26, 13.6, 15), { size: 0.22, color: dark ? '#4FC7B4' : '#0E7C6B' }); small('h = 15 + row', lp(14.2, 28.4, 15), { size: 0.22, color: ACC }); small('w = 15 + col', lp(15, 14, 39.5), { size: 0.22, color: ACC });
  small('text 0–14 (t = h = w)', lp(5, 6.5, 5), { size: 0.22, color: TXT }); small('text resumes at 38 = max + 1, ends at 57', lp(47, 49.5, 47), { size: 0.22, color: TXT });
  small('car token (23, 23, 24)', lp(23, 25.2, 24), { size: 0.22, color: ACC });
  station('b5', lat, {
    kick: 'DECK · B5 · get_rope_index', title: 'MRoPE positions: 3,025 tokens on a 3D grid', span: 14, at: V(XB5 + 3.2, YD + 1.8, 0),
    text: 'Every token gets three integers (t, h, w). Text tokens sit on the diagonal t = h = w and count up one by one (black dots). The 2,990 video tokens fill a box: t = 15 + 2s (two units per second of video), h = 15 + row, w = 15 + column. After the box, text resumes at the largest number used plus one, 38, so the whole 3,025-token prompt spans only positions 0–57. Inside every decoder layer these numbers rotate queries and keys: in each 128-number head, 16 rotation pairs turn with t, 24 with h, 24 with w.',
    ch: { s: ['comp', 'row and column kept as numbers', 'h and w survive the merger as rotation angles, not as pixels'], t: ['comp', 't counts half-seconds', 'absolute time: slices are 2 units apart because they are 1 s apart'], v: ['comp', 'shared axes', 'text uses the same three axes with t = h = w'] },
    dl: [['video t', '15, 17, …, 33'], ['video h', '15 – 27'], ['video w', '15 – 37'], ['after the video', '38 (vision_end) … 57'], ['rope_deltas', '57 + 1 − 3,025 = −2,967']],
    math: [
      { name: 'Position ids of video token (s, R, C)', tex: String.raw`\begin{aligned} (t,h,w) &= \big(s_0 + \lfloor s\,\tfrac{2}{f_s}\,\rho\rfloor,\;\; s_0 + R,\;\; s_0 + C\big)\\ \text{next text} &= \max(t,h,w) + 1\end{aligned}`,
        where: [['s_0', '15 = number of tokens before the video'], ['f_s', 'sampling fps (2), so 2/f_s = 1 s per slice'], ['\\rho', 'tokens_per_second = 2']], exTag: 'COMPUTED (transformers 5.24.1 and the official rule agree here)', ex: String.raw`\text{car: } (15+8,\ 15+8,\ 15+9) = (23,\ 23,\ 24),\qquad \max = 37 \Rightarrow 38` },
      { name: 'Which axis turns which rotation pair (Qwen2.5-VL, chunked)', tex: String.raw`\begin{aligned} \phi_j &= \mathrm{pos}_{a(j)}\;\omega_j,\qquad \omega_j = (10^{6})^{-j/64}\\ a(j)&=\begin{cases}t & 0\le j<16\\ h & 16\le j<40\\ w & 40\le j<64\end{cases}\end{aligned}`,
        where: [['j', 'rotation pair 0–63 of a 128-number head'], ['\\omega_j', 'its frequency (rope_theta = 10⁶)']], exTag: 'COMPUTED', ex: String.raw`\text{car, pair 0: } \phi_0 = 23\ \text{rad};\quad \text{pair 16: } \phi_{16} = 23\cdot10^{-1.5} \approx ${(23 * Math.pow(1e6, -16 / 64)).toFixed(3)}\ \text{rad}` }
    ],
    tags: ['FROM CODE get_rope_index (checked in Python on this exact prompt)', 'FROM CONFIG mrope_section [16, 24, 24], tokens_per_second 2', 'COMPUTED']
  });
  zoomLine(V(L.RX, 1.0, 0), V(XB5 + 2.5, YD - 2.2, 0));

  /* ================================================================ B6 · who can see whom (first mixing) */
  const XB6 = 142.8;
  hdr('B6', 'Decoder layer 1: who can see whom', V(XB6, YD + 4.15, 0));
  tagRow([['v', 'VISION ↔ TEXT · first mixing'], ['t', 'TIME · slices meet, forward only'], ['s', 'SPACE · raster-causal']], V(XB6, YD + 3.6, 0));
  const vmC = document.createElement('canvas'); vmC.width = 900; vmC.height = 900;
  { const g = vmC.getContext('2d'), b = [['T', 70], ['vs', 18]]; for (let s = 0; s < 10; s++) b.push(['s' + s, 62]); b.push(['ve', 18], ['Q', 84]);
    const tot = b.reduce((a, x) => a + x[1], 0), sc = 820 / tot, off = []; let acc = 60; b.forEach(x => { off.push(acc); acc += x[1] * sc; });
    g.fillStyle = dark ? '#1B1E23' : '#FFFFFF'; g.fillRect(0, 0, 900, 900);
    const C = { tt: dark ? '#5A606A' : '#B9BEC6', vt: dark ? '#7A4A30' : '#F2C4A6', tv: dark ? '#FF9A62' : '#C2410C', vvs: dark ? '#4FC7B4' : '#0E7C6B', vv: dark ? '#7A9DFF' : '#2456E0' };
    b.forEach((rb, i) => b.forEach((cb, j) => { if (j > i) return; const x0 = off[j], y0 = off[i], w = cb[1] * sc, h = rb[1] * sc;
      const rv = rb[0][0] === 's', cv = cb[0][0] === 's';
      let col = C.tt; if (rv && cv) col = i === j ? C.vv : C.vvs; else if (rv && !cv) col = C.vt; else if (!rv && cv) col = C.tv;
      g.fillStyle = col;
      if (i === j) { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y0 + h); g.lineTo(x0 + w, y0 + h); g.closePath(); g.fill(); } else g.fillRect(x0, y0, w, h); }));
    g.strokeStyle = dark ? '#3A3F47' : '#C8CCD2'; g.lineWidth = 1; off.forEach(o => { g.beginPath(); g.moveTo(o, 60); g.lineTo(o, 880); g.stroke(); g.beginPath(); g.moveTo(60, o); g.lineTo(880, o); g.stroke(); });
    g.font = '700 20px "JetBrains Mono",monospace'; g.fillStyle = dark ? '#B9BEC6' : '#4A505A'; g.textAlign = 'center';
    b.forEach((x, i) => { const lbl = x[0] === 'T' ? 'sys' : x[0] === 'Q' ? 'question' : x[0][0] === 's' ? x[0].slice(1) : ''; g.fillText(lbl, off[i] + x[1] * sc / 2, 44); g.save(); g.translate(40, off[i] + x[1] * sc / 2); g.rotate(-Math.PI / 2); g.fillText(lbl, 0, 6); g.restore(); });
    g.textAlign = 'left'; g.fillText('keys (who is read) →', 640, 22); }
  const vmap = card(4.8, 4.8, tx2d(vmC), V(XB6, YD + 0.9, 0));
  small('rows = queries (reader) · columns = keys (read) · not to scale', V(XB6, YD - 1.75, 0), { size: 0.21 });
  { arrow([V(XB6 + 2.9, YD + 0.9, 0), V(XB6 + 4.4, YD + 0.9, 0)], P.acc); small('next: decoder layer 1\n(main line, far below)', V(XB6 + 4.4, YD + 0.25, 0), { size: 0.22, color: ACC }); }
  station('b6', vmap, {
    kick: 'DECK · B6 · the causal mask in every decoder layer', title: 'Who can see whom: where mixing first happens', span: 7,
    text: 'The causal mask decides all mixing in the decoder. Video tokens see the system prompt (light orange) and earlier video only: slice 4 can read slices 0–3 (teal), which is the first time two slices ever meet, but never slices 5–9; inside its own slice a token sees only tokens above it or to its left (blue triangles). The question comes after the video, so video tokens never see it: the video is encoded without knowing what you asked. Question and answer tokens see everything before them (orange): this is where vision and text actually mix. Put the question before the video and the video tokens could read it, which is a design choice you control.',
    ch: { s: ['mix', 'raster-causal inside a slice', 'a video token reads tokens above or left of it in its own slice'], t: ['mix', 'forward only', 'slice s reads slices 0…s−1; earlier slices cannot be updated by later ones'], v: ['mix', 'text reads video', 'the question and the answer read all video tokens; video reads only the system prompt'] },
    dl: [['car token (1,404) reads', 'positions 0–1,404: system prompt, slices 0–3, slice 4 rows 0–7 and row 8 cols 0–9'], ['cannot read', 'slices 5–9, the question'], ['question token reads', 'all 2,990 video tokens']],
    math: [{ name: 'Causal attention (one head)', tex: String.raw`o_i = \sum_{j\le i}\operatorname{softmax}_j\!\Big(\frac{q_i\cdot k_j}{\sqrt{128}}\Big)\,v_j`, where: [['i,\\,j', 'sequence positions 0–3,024'], ['q_i,\\,k_j', 'MRoPE-rotated query and key']], exTag: 'COMPUTED', ex: String.raw`\text{car token } i = 1404:\ \ j\in\{0,\dots,1404\}\ \Rightarrow\ 1405\ \text{keys}` }],
    tags: ['FROM CODE causal mask (decoder)', 'STANDARD reading', 'COMPUTED']
  });
  zoomLine(V(L.decX(0), 1.6, 0), V(XB6, YD - 2.4, 0));

  /* ---------------------------------------------------------------- flows along the deck, views, walk order */
  flow([V(tX(0), YD + 0.35, 0.3), V(tX(10), YD + 0.35, 0.3), V(X2 + 5.5, YD + 1.25, 0.25), V(X3 + 1, YD + 1.4, 0.3), V(X4, YD + 1.3, 0.3), V(X5 + 1.3, YD + 2, 0.4), V(RIBX + 9, YD + 2, 0.5), V(X6, YD + 1, 0.3), V(X7, YD + 1.2, 0.3), V(X8, YD + 1.9, 0.3), V(X8 + 5.2, YD + 1.25, 0.3)], 60, P.data, 4, 0.12);
  flow([V(XB1, YD + 1.7, 0.3), V(XB1 + 3.1, YD + 1.2, 0.3), V(XB4 + 4, YD + 1.7, 0.5), V(XB4 + 13, YD + 1.7, 0.5), V(XB5 + 2, YD + 1, 0.3), V(XB6, YD + 0.9, 0.3)], 30, P.data, 3.5, 0.12);
  flow([V(XB2 + 6.5, YD + 1.5, 0.7), V(XT, YD + 1.5, 0.4), V(XB4 + 1, YD + 1.7, 0.5)], 10, P.data, 2.5, 0.1);
  const fitView = (x0, x1, yc) => () => { const a = Math.max(L.camera.aspect || 1.6, 0.45), w = x1 - x0, d = Math.min(150, w / (2 * 0.344 * a) * 1.02 + 2); const c = V((x0 + x1) / 2, yc, 0); return [c.clone().add(V(0, d * 0.22, d)), c]; };
  L.VIEWS.deck1 = fitView(-49, 14, YD + 1.2);
  L.VIEWS.deck2 = fitView(13, 71, YD + 1.4);
  L.VIEWS.deck3 = fitView(71, 149, YD + 2.0);
  const firstOf = { deck1: 'p1', deck2: 'p4', deck3: 'b1' };
  document.getElementById('views').addEventListener('click', e => { const b = e.target.closest('button'); if (b && firstOf[b.dataset.view]) { L.showInfo(firstOf[b.dataset.view]); L.focus(firstOf[b.dataset.view]); } });
  // walk order: P stations, then B stations (sub-items stay reachable by tapping)
  DECK.length = 0; ['p1', 'p1_rib', 'p2', 'p2_lens', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p8_reorder', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6'].forEach(id => DECK.push(id));
  label('ZOOM DECK · the input path at full detail (tap any station)', V(tX(5), YD + 5.6, 0), { size: 0.55 });
  L.DECK_INFO = { IDX, TS, CAR, PV, WI, carNew };
  L.refresh();
})();
