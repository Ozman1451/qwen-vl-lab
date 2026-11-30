/* Engine: the real token, position and memory arithmetic of Qwen2.5-VL-3B (and Qwen3-VL-4B for comparison).
   Mirrors qwen-vl-utils 0.0.14 (smart_resize, smart_nframes, fetch_video budget) and the official
   MRoPE rule (QwenLM rope2d.get_rope_index_25). Tested against tools/reference_numbers.py. */
(function (root) {
  'use strict';

  const MODELS = {
    q25: {
      id: 'q25', name: 'Qwen2.5-VL-3B',
      patch: 14, tPatch: 2, merge: 2, factor: 28,
      vit: { depth: 32, hidden: 1280, heads: 16, headDim: 80, inter: 3420, windowPx: 112, fullAtt: [7, 15, 23, 31], ropeTheta: 1e4 },
      merger: { inDim: 5120, hidden: 5120, out: 2048 },
      llm: { layers: 36, hidden: 2048, heads: 16, kvHeads: 2, headDim: 128, inter: 11008, vocab: 151936,
             ropeTheta: 1e6, mropeSection: [16, 24, 24], interleaved: false, maxPos: 128000, tied: true },
      tokensPerSecond: 2, timestampsInText: false, deepstack: null,
      params: { vit: 668684288, llm: 3085938688, total: 3754622976 }
    },
    q3: {
      id: 'q3', name: 'Qwen3-VL-4B',
      patch: 16, tPatch: 2, merge: 2, factor: 32,
      vit: { depth: 24, hidden: 1024, heads: 16, headDim: 64, inter: 4096, windowPx: null, fullAtt: null, ropeTheta: null },
      merger: { inDim: 4096, hidden: 4096, out: 2560 },
      llm: { layers: 36, hidden: 2560, heads: 32, kvHeads: 8, headDim: 128, inter: 9728, vocab: 151936,
             ropeTheta: 5e6, mropeSection: [24, 20, 20], interleaved: true, maxPos: 262144, tied: null },
      tokensPerSecond: null, timestampsInText: true, deepstack: [5, 11, 17],
      params: null
    }
  };

  const VIDEO = { FPS: 2.0, FRAME_FACTOR: 2, FPS_MIN_FRAMES: 4, FPS_MAX_FRAMES: 768,
                  VIDEO_MIN_TOKEN_NUM: 128, VIDEO_MAX_TOKEN_NUM: 768, MODEL_SEQ_LEN: 128000 };

  /* Python's round(): round half to even on the double value. */
  function pyRound(x) {
    const f = Math.floor(x), d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return (f % 2 === 0) ? f : f + 1;
  }
  const roundBy = (n, f) => pyRound(n / f) * f;
  const ceilBy = (n, f) => Math.ceil(n / f) * f;
  const floorBy = (n, f) => Math.floor(n / f) * f;

  /* qwen_vl_utils.smart_resize */
  function smartResize(height, width, factor, minPixels, maxPixels) {
    if (Math.max(height, width) / Math.min(height, width) > 200) throw new Error('aspect ratio over 200');
    let hBar = Math.max(factor, roundBy(height, factor));
    let wBar = Math.max(factor, roundBy(width, factor));
    if (hBar * wBar > maxPixels) {
      const beta = Math.sqrt((height * width) / maxPixels);
      hBar = floorBy(height / beta, factor);
      wBar = floorBy(width / beta, factor);
    } else if (hBar * wBar < minPixels) {
      const beta = Math.sqrt(minPixels / (height * width));
      hBar = ceilBy(height * beta, factor);
      wBar = ceilBy(width * beta, factor);
    }
    return [hBar, wBar];
  }

  /* qwen_vl_utils.smart_nframes (fps branch) */
  function smartNframes(totalFrames, videoFps, fps) {
    const minFrames = ceilBy(VIDEO.FPS_MIN_FRAMES, VIDEO.FRAME_FACTOR);
    const maxFrames = floorBy(Math.min(VIDEO.FPS_MAX_FRAMES, totalFrames), VIDEO.FRAME_FACTOR);
    let n = totalFrames / videoFps * fps;
    n = Math.min(Math.min(Math.max(n, minFrames), maxFrames), totalFrames);
    n = floorBy(n, VIDEO.FRAME_FACTOR);
    if (!(VIDEO.FRAME_FACTOR <= n && n <= totalFrames)) throw new Error('video too short for 2 frames');
    return n;
  }

  /* torch.linspace(0, total-1, n).round() */
  function frameIndices(total, n) {
    if (n === 1) return [0];
    const step = (total - 1) / (n - 1);
    const out = [];
    for (let i = 0; i < n; i++) out.push(pyRound(i * step));
    return out;
  }

  /* Full plan for one video + prompt.  textBefore = text tokens before <|vision_start|>,
     textAfter = tokens after <|vision_end|> up to and including "assistant\n". */
  function videoPlan(opts) {
    const m = MODELS[opts.model || 'q25'];
    const width = opts.width, height = opts.height, duration = opts.duration, srcFps = opts.srcFps, fps = opts.fps;
    const textBefore = opts.textBefore == null ? 14 : opts.textBefore;
    const textAfter = opts.textAfter == null ? 15 : opts.textAfter;
    const generated = opts.generated || 0;
    const factor = m.factor;
    const totalFrames = Math.round(duration * srcFps);
    const nframes = smartNframes(totalFrames, srcFps, fps);
    const idx = frameIndices(totalFrames, nframes);
    const sampleFps = nframes / Math.max(totalFrames, 1e-6) * srcFps;
    const minPixels = VIDEO.VIDEO_MIN_TOKEN_NUM * factor * factor;
    const totalPixels = VIDEO.MODEL_SEQ_LEN * factor * factor * 0.9;
    const maxPixels = Math.max(Math.min(VIDEO.VIDEO_MAX_TOKEN_NUM * factor * factor, totalPixels / nframes * VIDEO.FRAME_FACTOR),
                               Math.floor(minPixels * 1.05));
    const [rh, rw] = smartResize(height, width, factor, minPixels, maxPixels);
    const gridT = nframes / m.tPatch, gridH = rh / m.patch, gridW = rw / m.patch;
    const llmH = gridH / m.merge, llmW = gridW / m.merge;
    const tokensPerSlice = llmH * llmW;
    const videoTokens = gridT * tokensPerSlice;
    const patches = gridT * gridH * gridW;
    const secondPerGrid = m.tPatch / sampleFps;
    // per-slice timestamps (seconds): mean of the two frames' source times
    const sliceTimes = [];
    for (let k = 0; k < gridT; k++) sliceTimes.push((idx[2 * k] + idx[2 * k + 1]) / 2 / srcFps);
    let tPos = [], start = textBefore + 1, nextOfficial, nextTf524, extraText = 0, perSliceExtra = 0;
    if (m.id === 'q25') {
      const interval = secondPerGrid * m.tokensPerSecond;
      for (let k = 0; k < gridT; k++) tPos.push(Math.floor(k * interval));
      nextOfficial = Math.max(tPos[gridT - 1], llmH - 1, llmW - 1) + start + 1;
      nextTf524 = start + Math.floor(Math.max(gridH, gridW) / 2);
    } else {
      // Qwen3-VL: each temporal patch = "<x.x seconds>" text + <|vision_start|> + tokens + <|vision_end|>
      perSliceExtra = 0;
      for (let k = 0; k < gridT; k++) {
        const ts = sliceTimes[k].toFixed(1);
        perSliceExtra += timestampTokens(ts) + 2;
      }
      extraText = perSliceExtra - 2; // the outer vision_start/end of q25 layout are not used
      nextOfficial = null; nextTf524 = null;
    }
    const seqLen = (m.id === 'q25')
      ? textBefore + 1 + videoTokens + 1 + textAfter
      : textBefore + videoTokens + perSliceExtra + textAfter;
    const kvPerToken = kvBytesPerToken(m);
    return {
      model: m.id, width, height, duration, srcFps, fps, totalFrames, nframes, frameIdx: idx, sampleFps,
      minPixels, maxPixels, rh, rw, gridT, gridH, gridW, llmH, llmW, tokensPerSlice, videoTokens, patches,
      secondPerGrid, sliceTimes, tPos, start, nextOfficial, nextTf524, textBefore, textAfter, extraText,
      seqLen, generated, totalTokens: seqLen + generated, kvPerToken, kvBytes: (seqLen + generated) * kvPerToken
    };
  }

  /* Approximate token count of "<3.0 seconds>" (digits are single tokens in the Qwen tokenizer). */
  function timestampTokens(ts) { return ts.replace('.', '').length + 4; }

  function kvBytesPerToken(m, bytes) { const b = bytes || 2; return 2 * m.llm.layers * m.llm.kvHeads * m.llm.headDim * b; }

  function imagePlan(width, height, model) {
    const m = MODELS[model || 'q25'];
    const [rh, rw] = smartResize(height, width, m.factor, 4 * m.factor * m.factor, 16384 * m.factor * m.factor);
    const gh = rh / m.patch, gw = rw / m.patch;
    return { rh, rw, gridH: gh, gridW: gw, tokens: (gh / m.merge) * (gw / m.merge) };
  }

  /* Window layout of one temporal slice (ViT window attention), in merged-token units of 4x4 = 8x8 patches. */
  function windows(plan) {
    const m = MODELS[plan.model];
    const ws = m.vit.windowPx / m.merge / m.patch; // 4 merged tokens = 8 patches
    const out = [];
    for (let r = 0; r < plan.llmH; r += ws) {
      for (let c = 0; c < plan.llmW; c += ws) {
        const h = Math.min(ws, plan.llmH - r), w = Math.min(ws, plan.llmW - c);
        out.push({ r, c, h, w, patches: h * w * 4 });
      }
    }
    return out;
  }

  /* attention pairs per slice: windowed vs full */
  function vitCost(plan) {
    const n = plan.gridH * plan.gridW;
    const win = windows(plan).reduce((a, w) => a + w.patches * w.patches, 0);
    return { patchesPerSlice: n, fullPairs: n * n, windowPairs: win, windows: windows(plan).length };
  }

  /* MRoPE (t,h,w) of the k-th video token (0-based within the video block) */
  function videoTokenPos(plan, k) {
    const per = plan.tokensPerSlice;
    const s = Math.floor(k / per), r = Math.floor((k % per) / plan.llmW), c = k % plan.llmW;
    return { slice: s, row: r, col: c, t: plan.tPos[s] + plan.start, h: r + plan.start, w: c + plan.start };
  }

  /* rotation angle (radians) of frequency pair j for a given (t,h,w) under the model's MRoPE layout */
  function mropeAxis(m, j) {
    const [st, sh, sw] = m.llm.mropeSection;
    if (!m.llm.interleaved) return j < st ? 't' : (j < st + sh ? 'h' : 'w');
    // Qwen3-VL interleaved: j%3==1 -> h (j < 3*sh), j%3==2 -> w (j < 3*sw), else t
    if (j % 3 === 1 && j < 3 * sh) return 'h';
    if (j % 3 === 2 && j < 3 * sw) return 'w';
    return 't';
  }
  function invFreq(m, j) { return Math.pow(m.llm.ropeTheta, -2 * j / m.llm.headDim); }

  function fmtBytes(b) {
    if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(2) + ' GiB';
    if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(1) + ' MiB';
    if (b >= 1024) return (b / 1024).toFixed(1) + ' KiB';
    return b + ' B';
  }
  const fmtInt = n => Math.round(n).toLocaleString('en-US');

  const api = { MODELS, VIDEO, pyRound, smartResize, smartNframes, frameIndices, videoPlan, imagePlan, windows, vitCost,
                videoTokenPos, mropeAxis, invFreq, kvBytesPerToken, timestampTokens, fmtBytes, fmtInt };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Engine = api;
})(typeof window !== 'undefined' ? window : globalThis);
