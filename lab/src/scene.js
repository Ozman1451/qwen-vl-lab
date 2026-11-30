/* The running example: an original, drawn street scene (no real footage).
   Three large objects with known tracks, so every figure can show where they land in patches and tokens. */
(function (root) {
  'use strict';
  const BASE_W = 640, BASE_H = 360;

  // piecewise-linear keyframes in base 640x360 coordinates: [t, x]
  const OBJECTS = [
    { id: 1, name: 'red car', color: '#C62F25', dark: '#7E1B14', y: 238, w: 124, h: 50,
      keys: [[0, 20], [3, 250], [5, 250], [10, 500]] },
    { id: 2, name: 'blue car', color: '#2F5DA8', dark: '#1B386A', y: 190, w: 118, h: 46, flip: true,
      keys: [[0, 500], [10, 20]] },
    { id: 3, name: 'yellow van', color: '#E3A813', dark: '#8C6406', y: 132, w: 132, h: 58, van: true,
      keys: [[0, 430], [10, 430]] }
  ];

  function xAt(o, t) {
    const k = o.keys;
    if (t <= k[0][0]) return k[0][1];
    for (let i = 1; i < k.length; i++) {
      if (t <= k[i][0]) { const a = k[i - 1], b = k[i]; return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0]); }
    }
    return k[k.length - 1][1];
  }
  /* box in base coordinates at time t (seconds): [x1, y1, x2, y2]; time wraps after 10 s so long videos keep moving */
  function boxAt(o, t) {
    const tt = t % 10.0001;
    const x = xAt(o, tt);
    return [x, o.y, x + o.w, o.y + o.h];
  }

  function drawCar(g, o, t, sx, sy) {
    const [x1, y1, x2, y2] = boxAt(o, t);
    const X = x1 * sx, Y = y1 * sy, W = (x2 - x1) * sx, H = (y2 - y1) * sy;
    g.fillStyle = 'rgba(0,0,0,0.18)';
    g.fillRect(X + W * 0.04, Y + H * 0.9, W * 0.94, H * 0.16);
    g.fillStyle = o.color;
    if (o.van) {
      g.fillRect(X, Y, W, H * 0.82);
      g.fillStyle = 'rgba(255,255,255,0.75)';
      const front = o.flip ? X + W * 0.06 : X + W * 0.72;
      g.fillRect(front, Y + H * 0.12, W * 0.22, H * 0.3);
    } else {
      g.fillRect(X, Y + H * 0.38, W, H * 0.44);
      g.beginPath();
      g.moveTo(X + W * 0.2, Y + H * 0.4); g.lineTo(X + W * 0.32, Y + H * 0.06);
      g.lineTo(X + W * 0.7, Y + H * 0.06); g.lineTo(X + W * 0.84, Y + H * 0.4); g.closePath(); g.fill();
      g.fillStyle = 'rgba(255,255,255,0.78)';
      g.fillRect(X + W * 0.35, Y + H * 0.14, W * 0.15, H * 0.22);
      g.fillRect(X + W * 0.53, Y + H * 0.14, W * 0.14, H * 0.22);
    }
    g.fillStyle = '#1A1A1A';
    const r = H * 0.16;
    for (const cx of [X + W * 0.22, X + W * 0.78]) { g.beginPath(); g.arc(cx, Y + H * 0.84, r, 0, Math.PI * 2); g.fill(); }
    g.fillStyle = o.dark;
    g.fillRect(o.flip ? X + W * 0.02 : X + W * 0.93, Y + H * 0.5, W * 0.05, H * 0.1);
  }

  /* draw the scene at time t into a 2D context of size W x H */
  function draw(g, W, H, t) {
    const sx = W / BASE_W, sy = H / BASE_H;
    g.fillStyle = '#BFD3DE'; g.fillRect(0, 0, W, H);                // sky
    const blds = [[0, 40, 90, 110, '#9AA4AE'], [90, 18, 80, 132, '#B7AE9F'], [170, 52, 110, 98, '#A5998A'],
                  [280, 28, 70, 122, '#8E99A4'], [350, 60, 120, 90, '#B5A68F'], [470, 30, 90, 120, '#9CA7B1'], [560, 48, 80, 102, '#AD9F8B']];
    for (const [x, y, w, h, c] of blds) {
      g.fillStyle = c; g.fillRect(x * sx, y * sy, w * sx, h * sy);
      g.fillStyle = 'rgba(255,255,255,0.35)';
      for (let wy = y + 10; wy < y + h - 14; wy += 18) for (let wx = x + 8; wx < x + w - 12; wx += 16) g.fillRect(wx * sx, wy * sy, 7 * sx, 9 * sy);
    }
    g.fillStyle = '#CFCAC0'; g.fillRect(0, 150 * sy, W, 32 * sy);   // far sidewalk
    g.fillStyle = '#5C6066'; g.fillRect(0, 182 * sy, W, 118 * sy);  // road
    g.fillStyle = '#E9E4D6';
    for (let x = 0; x < BASE_W; x += 60) g.fillRect(x * sx, 238 * sy, 34 * sx, 3 * sy); // lane marks
    g.fillStyle = '#CFCAC0'; g.fillRect(0, 300 * sy, W, 60 * sy);   // near sidewalk
    g.fillStyle = '#B4AEA2'; g.fillRect(0, 300 * sy, W, 4 * sy);
    // traffic light (why the red car waits from 3 s to 5 s)
    const tt = t % 10.0001, red = tt >= 2.6 && tt < 5;
    g.fillStyle = '#2A2C30'; g.fillRect(392 * sx, 248 * sy, 6 * sx, 56 * sy); g.fillRect(384 * sx, 226 * sy, 22 * sx, 26 * sy);
    g.fillStyle = red ? '#E2382B' : '#4D2321'; g.beginPath(); g.arc(395 * sx, 233 * sy, 4.5 * sx, 0, 7); g.fill();
    g.fillStyle = red ? '#1F3A25' : '#3CC266'; g.beginPath(); g.arc(395 * sx, 245 * sy, 4.5 * sx, 0, 7); g.fill();
    // pedestrian
    const px = 90 + 16 * (tt), py = 306;
    g.fillStyle = '#3C3A55'; g.fillRect((px) * sx, (py + 14) * sy, 10 * sx, 22 * sy);
    g.fillStyle = '#E0B08A'; g.beginPath(); g.arc((px + 5) * sx, (py + 8) * sy, 6 * sx, 0, 7); g.fill();
    for (const o of [OBJECTS[2], OBJECTS[1], OBJECTS[0]]) drawCar(g, o, t, sx, sy);
  }

  /* offscreen render, reused */
  const cache = new Map();
  function canvasAt(W, H, t) {
    const key = W + 'x' + H + '@' + t.toFixed(3);
    if (cache.has(key)) return cache.get(key);
    const c = (typeof document !== 'undefined') ? document.createElement('canvas') : null;
    if (!c) return null;
    c.width = W; c.height = H;
    draw(c.getContext('2d'), W, H, t);
    if (cache.size > 80) cache.delete(cache.keys().next().value);
    cache.set(key, c);
    return c;
  }

  /* which merged-token cells (row, col) an object covers in a resized frame of rw x rh */
  function tokenCells(o, t, rw, rh, cell) {
    const sx = rw / BASE_W, sy = rh / BASE_H;
    const [x1, y1, x2, y2] = boxAt(o, t);
    const c1 = Math.floor(x1 * sx / cell), c2 = Math.floor((x2 * sx - 0.01) / cell);
    const r1 = Math.floor(y1 * sy / cell), r2 = Math.floor((y2 * sy - 0.01) / cell);
    const out = [];
    for (let r = r1; r <= r2; r++) for (let c = c1; c <= c2; c++) out.push([r, c]);
    return out;
  }

  root.Scene = { BASE_W, BASE_H, OBJECTS, boxAt, draw, canvasAt, tokenCells };
})(typeof window !== 'undefined' ? window : globalThis);
