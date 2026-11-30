// node test/engine.test.js  — compares the JS engine with numbers produced by the real qwen-vl-utils code
const assert = require('assert');
const E = require('../src/engine.js');
const ref = require('./reference.json');
let n = 0;
for (const c of ref.videos) {
  const i = c.input;
  const p = E.videoPlan({ width: i.width, height: i.height, duration: i.duration_s, srcFps: i.src_fps, fps: i.fps });
  const tag = JSON.stringify(i);
  assert.strictEqual(p.totalFrames, c.total_frames, tag + ' totalFrames');
  assert.strictEqual(p.nframes, c.nframes, tag + ' nframes');
  assert.deepStrictEqual(p.frameIdx, c.frame_indices, tag + ' indices');
  assert.ok(Math.abs(p.sampleFps - c.sample_fps) < 1e-9, tag + ' sampleFps');
  assert.ok(Math.abs(p.maxPixels - c.max_pixels) < 1e-6, tag + ' maxPixels');
  assert.strictEqual(p.rh, c.resized_h, tag + ' rh'); assert.strictEqual(p.rw, c.resized_w, tag + ' rw');
  assert.strictEqual(p.gridT, c.grid_t); assert.strictEqual(p.gridH, c.grid_h); assert.strictEqual(p.gridW, c.grid_w);
  assert.strictEqual(p.videoTokens, c.video_tokens, tag + ' tokens');
  assert.deepStrictEqual(p.tPos, c.t_positions, tag + ' tpos');
  assert.strictEqual(p.nextOfficial, c.next_text_pos_official, tag + ' next official');
  assert.strictEqual(p.nextTf524, c.next_text_pos_tf524, tag + ' next tf');
  assert.strictEqual(p.seqLen, c.seq_len, tag + ' seq');
  assert.strictEqual(p.kvBytes, c.kv_bytes, tag + ' kv');
  n++;
}
for (const c of ref.images) {
  const p = E.imagePlan(c.input.width, c.input.height);
  assert.strictEqual(p.rh, c.resized_h); assert.strictEqual(p.rw, c.resized_w); assert.strictEqual(p.tokens, c.tokens);
  n++;
}
assert.strictEqual(E.kvBytesPerToken(E.MODELS.q25), ref.kv_bytes_per_token);
assert.strictEqual(E.kvBytesPerToken(E.MODELS.q3), 147456);
assert.strictEqual(E.MODELS.q25.params.total, ref.params.total);
// windows: 640x360 -> llm grid 13x23, windows of 4x4 merged tokens
const p = E.videoPlan({ width: 640, height: 360, duration: 10, srcFps: 30, fps: 2 });
const w = E.windows(p);
assert.strictEqual(w.length, 4 * 6);
assert.strictEqual(w.reduce((a, x) => a + x.patches, 0), p.gridH * p.gridW);
// interleaved axis assignment (Qwen3-VL): 24 t, 20 h, 20 w
const cnt = { t: 0, h: 0, w: 0 };
for (let j = 0; j < 64; j++) cnt[E.mropeAxis(E.MODELS.q3, j)]++;
assert.deepStrictEqual(cnt, { t: 24, h: 20, w: 20 });
const cnt2 = { t: 0, h: 0, w: 0 };
for (let j = 0; j < 64; j++) cnt2[E.mropeAxis(E.MODELS.q25, j)]++;
assert.deepStrictEqual(cnt2, { t: 16, h: 24, w: 24 });
console.log('engine OK —', n, 'reference cases match');
