/* Enrichment for the main line and the cut-aways: what each stage does to space, time and the vision-text split,
   named formulas (rendered with KaTeX in the info card), 3D tag chips, and the compression ledger.
   Numbers: released Qwen2.5-VL-3B config, qwen-vl-utils 0.0.14, transformers 5.24.1, the example run (640x360, 10 s, 30 fps). */
(function () {
  'use strict';
  const L = window.L3D;
  if (!L) return;
  const { V, chips, comps } = L;
  const R = String.raw;
  const N0 = ['none', '—', ''];
  const set = (ids, info) => [].concat(ids).forEach(id => { if (comps[id]) Object.assign(comps[id], info); });
  const range = (pre, n) => Array.from({ length: n }, (_, i) => pre + i);

  /* reusable formulas */
  const RMS = { name: 'RMSNorm', tex: R`\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d}x_i^2+\varepsilon}}\odot g`, where: [['d', 'width (1,280 vision, 2,048 language)'], ['g', 'learned gain, one number per channel'], ['\\varepsilon', '10⁻⁶']] };
  const SWI_V = { name: 'SwiGLU MLP (vision, with biases)', tex: R`\operatorname{MLP}(x) = W_{\mathrm{down}}\big(\operatorname{SiLU}(W_{\mathrm{gate}}x+b_g)\odot(W_{\mathrm{up}}x+b_u)\big)+b_d,\qquad \operatorname{SiLU}(u)=u\,\sigma(u)`, where: [['W_{\\mathrm{gate}},\\,W_{\\mathrm{up}}', '3,420 × 1,280'], ['W_{\\mathrm{down}}', '1,280 × 3,420'], ['\\odot', 'element-wise product']] };
  const SWI_L = { name: 'SwiGLU MLP (decoder, no bias)', tex: R`\operatorname{MLP}(x) = W_{\mathrm{down}}\big(\operatorname{SiLU}(W_{\mathrm{gate}}x)\odot W_{\mathrm{up}}x\big)`, where: [['W_{\\mathrm{gate}},\\,W_{\\mathrm{up}}', '11,008 × 2,048'], ['W_{\\mathrm{down}}', '2,048 × 11,008']], exTag: 'MEANING', ex: R`\text{per token only: the MLP never moves information between positions}` };
  const VBLOCK = { name: 'One vision block (pre-norm residual)', tex: R`\begin{aligned} h' &= h + W_o\,\operatorname{Attn}_{\mathcal W}\!\big(\operatorname{RoPE}_{2D}(W_{qkv}\operatorname{RMSNorm}(h)+b_{qkv})\big)+b_o\\ h'' &= h' + \operatorname{MLP}(\operatorname{RMSNorm}(h'))\end{aligned}`, where: [['h', '11,960 × 1,280 (all patches of the clip)'], ['\\mathcal W', 'window (≤ 64 patches) or whole slice (blocks 7, 15, 23, 31)']], exTag: 'COMPUTED', ex: R`\text{params} = 4{,}919{,}040 + 1{,}639{,}680 + 3\cdot\ldots = 19{,}702{,}200\ \text{per block}` };
  const WATT = { name: 'Window attention (one head of 16)', tex: R`o_i = \sum_{j\in\mathcal W(i)}\operatorname{softmax}_j\!\Big(\frac{q_i\cdot k_j}{\sqrt{80}}\Big)v_j`, where: [['\\mathcal W(i)', 'patches in i\'s 8×8 window, or its slice in full blocks; never another slice']] };
  const ROPE2 = { name: '2D RoPE (vision)', tex: R`\begin{aligned} \theta_d&=\begin{cases}p\,\omega_d & 0\le d<20\\ q\,\omega_{d-20} & 20\le d<40\end{cases},\qquad \omega_k = 10000^{-k/20}\\ (x_d,x_{d+40})&\mapsto R(\theta_d)\,(x_d,x_{d+40})\end{aligned}`, where: [['p,\\,q', 'patch row and column'], ['R(\\theta)', '2×2 rotation']] };
  const MERGE = { name: 'Merger', tex: R`\begin{aligned} m &= W_2\,\operatorname{GELU}\!\big(W_1[\bar z_1;\bar z_2;\bar z_3;\bar z_4]+b_1\big)+b_2\\ \bar z_k&=\operatorname{RMSNorm}(z_k)\end{aligned}`, where: [['z_1..z_4', 'a 2×2 block of patch vectors (1,280 each)'], ['W_1', '5,120 × 5,120'], ['W_2', '2,048 × 5,120']], exTag: 'COMPUTED', ex: R`\tfrac{11{,}960}{4} = 2{,}990\ \text{tokens};\quad \tfrac{4\cdot1280}{2048} = 2.5\times\ \text{fewer numbers per block}` };
  const GQA = { name: 'Grouped-query attention with MRoPE and causal mask', tex: R`o^{(h)}_i = \sum_{j\le i}\operatorname{softmax}_j\!\Big(\frac{\tilde q^{(h)}_i\cdot\tilde k^{(g)}_j}{\sqrt{128}}\Big)v^{(g)}_j,\qquad g=\Big\lfloor\frac{h}{8}\Big\rfloor`, where: [['h', 'query head 0–15'], ['g', 'key/value head 0–1 (shared by 8 query heads)'], ['\\tilde q,\\,\\tilde k', 'queries and keys after MRoPE rotation; values are not rotated']], exTag: 'MEANING', ex: R`j\le i:\ \text{a token reads only itself and earlier positions}` };
  const QKV_L = { name: 'Projections (with bias)', tex: R`\begin{aligned} q &= W_q x + b_q\in\mathbb R^{16\times128}\\ k &= W_k x + b_k\in\mathbb R^{2\times128}\\ v &= W_v x + b_v\in\mathbb R^{2\times128}\end{aligned}`, where: [['x', 'RMSNorm of the token\'s 2,048-vector']] };
  const MROPE = { name: 'MRoPE rotation (chunked, Qwen2.5-VL)', tex: R`\begin{aligned} \phi_j &= \mathrm{pos}_{a(j)}\,\omega_j,\qquad \omega_j = (10^6)^{-j/64}\\ a(j) &= t\ (j<16),\ \ h\ (16\le j<40),\ \ w\ (40\le j<64)\end{aligned}`, where: [['j', 'rotation pair 0–63 of a 128-number head'], ['\\mathrm{pos}', 'the token\'s (t, h, w); text has t = h = w']] };
  const KVB = { name: 'KV cache size', tex: R`\begin{aligned} B_{\mathrm{token}} &= 2\cdot L\cdot H_{kv}\cdot d_h\cdot 2\ \text{bytes}\\ &= 2\cdot36\cdot2\cdot128\cdot2 = 36{,}864\end{aligned}`, where: [['2', 'keys and values'], ['L', '36 layers'], ['H_{kv}', '2 KV heads'], ['d_h', '128']], exTag: 'COMPUTED', ex: R`3025\cdot 36{,}864 = 111{,}513{,}600\ \text{B} \approx 106.3\ \text{MiB}` };
  const LOGIT = { name: 'Output head (tied) and softmax', tex: R`\begin{aligned} \ell &= E\,\operatorname{RMSNorm}(h^{(36)}_{\mathrm{last}})\\ p_k &= \frac{e^{\ell_k}}{\sum_{k'} e^{\ell_{k'}}}\end{aligned}`, where: [['E', 'the 151,936 × 2,048 embedding table'], ['\\ell_k', 'score of vocabulary token k']] };

  /* ------------------------------------------------ main line */
  set('frames', {
    ch: { s: ['none', 'raw pixels', '640 × 360 per frame'], t: ['none', 'all 300 frames', '33 ms apart'], v: N0 },
    math: [{ name: 'The raw video tensor', tex: R`\begin{aligned} X&\in\{0,\dots,255\}^{N\times H\times W\times3}\\ N H W\cdot3 &= 300\cdot360\cdot640\cdot3 = 207{,}360{,}000\end{aligned}`, where: [['N', 'frames (300)'], ['H,\\,W', '360, 640 pixels']] }],
    more: 'deck1' });
  set('sampler', {
    ch: { s: ['comp', 'resampled to 644 × 364', 'multiples of 28; large videos are shrunk to the pixel budget here'], t: ['comp', '÷15: keeps 20 of 300 frames', 'one frame every 0.5 s; nothing between them is seen'], v: N0 },
    math: [
      { name: 'Frame count and indices', tex: R`\begin{aligned} n &= 2\Big\lfloor\tfrac12\min\big(\max(\tfrac{N}{F}f,4),M\big)\Big\rfloor = 20\\ i_k &= \operatorname{round}\!\big(k\tfrac{N-1}{n-1}\big)\end{aligned}`, where: [['N,\\,F,\\,f', '300 frames, 30 fps, 2 fps target']], exTag: 'COMPUTED', ex: R`i = 0, 16, 31, 47, 63, 79, 94, 110, 126, 142, \ldots, 299` },
      { name: 'smart_resize', tex: R`\tilde h = 28\operatorname{round}(h/28) = 364,\qquad \tilde w = 28\operatorname{round}(w/28) = 644`, where: [['28', 'patch 14 × merge 2: one token covers 28 × 28 px']] }],
    tags: ['FROM CODE qwen-vl-utils 0.0.14', 'COMPUTED', 'Deck ① shows every step'] });
  set('patch', {
    ch: { s: ['comp', '14 × 14 px → one vector', 'token count per frame ÷196; numbers per token 1,176 → 1,280, so no information has to be lost'], t: ['comp', '÷2: two frames → one vector', 'a learned linear blend of the pair: average, difference, or both'], v: N0 },
    math: [{ name: 'Patch embedding (Conv3d = matrix product)', tex: R`z = W v,\quad W\in\mathbb R^{1280\times1176},\quad v = \mathrm{vec}\big(\hat x[c,\tau,y,x]\big)`, where: [['v', 'one 2 × 14 × 14 × 3 brick, flattened (colour, frame, row, column)']], exTag: 'COMPUTED', ex: R`10\cdot26\cdot46 = 11{,}960\ \text{bricks},\quad 1280\cdot1176 = 1{,}505{,}280\ \text{params}` }],
    tags: ['FROM CODE Qwen2_5_VisionPatchEmbed', 'FROM CONFIG', 'Deck ② P5–P7 shows the real numbers'] });
  set(range('vit', 32), {
    ch: { s: ['mix', 'mixes patches', 'inside 112 px windows in 28 blocks; across the whole slice in blocks 7, 15, 23, 31; token count unchanged'], t: ['none', 'never across slices', 'cu_seqlens restarts attention at every slice boundary'], v: ['none', 'no text', 'the vision encoder never sees the prompt'] },
    math: [VBLOCK, WATT, ROPE2] });
  set('merger', {
    ch: { s: ['comp', '÷4 tokens (2 × 2 → 1)', 'and 5,120 → 2,048 numbers per token: the first real bottleneck'], t: ['none', 'slices separate', ''], v: ['comp', 'now word-vector width', '2,048 = the decoder width; nothing mixed yet'] },
    math: [MERGE] });
  set('text', {
    ch: { s: N0, t: N0, v: ['comp', 'text ids', 'exact Qwen2 tokenization of the example prompt'] },
    dl: [['text tokens', '35 (14 before the video, 2 vision markers, 19 after) — exact'], ['placeholder', '<|video_pad|> 151656, expanded to 2,990'], ['special ids', 'im_start 151644 · im_end 151645 · vision_start 151652 · vision_end 151653']],
    math: [{ name: 'Sequence length', tex: R`N = 14 + 1 + 2990 + 1 + 19 = 3025`, where: [] }],
    tags: ['FROM TOKENIZER Qwen2 vocab (validated)', 'FROM CONFIG', 'Deck ③ B2'] });
  set('embed', {
    ch: { s: N0, t: N0, v: ['comp', 'ids → 2,048-vectors', 'the same space the merger writes into'] },
    math: [{ name: 'Lookup', tex: R`e_i = E_{[\mathrm{id}_i]} = \mathbf 1_{\mathrm{id}_i}^{\top}E,\quad E\in\mathbb R^{151936\times2048}`, where: [], exTag: 'EXAMPLE', ex: R`e(\text{" car"}) = E_{[1803]}` }],
    tags: ['FROM CONFIG tie_word_embeddings', 'Deck ③ B3 explains it in full'] });
  set('splice', {
    ch: { s: N0, t: ['none', 'slices in time order', ''], v: ['comp', 'side by side, not mixed', 'the first mixing happens in decoder layer 1'] },
    math: [{ name: 'Masked scatter', tex: R`\begin{aligned} X_{15+m} &= M_m\qquad (m=0,\dots,2989)\\ X_i &= E_{[\mathrm{id}_i]}\qquad \text{otherwise}\end{aligned}`, where: [['M', 'merger output, 2,990 × 2,048']] }] });
  set('mrope', {
    ch: { s: ['comp', 'h, w = row, column', 'kept as rotation angles'], t: ['comp', 't = 15 + 2 per slice', 'absolute time, 2 units per second'], v: ['comp', 'shared axes', 'text uses t = h = w'] },
    dl: [['position ids', '[3, 1, 3,025]'], ['video t / h / w', '15–33 (step 2) / 15–27 / 15–37'], ['text after video', '38 … 57'], ['rope_theta', '1,000,000'], ['sections', 't 16 · h 24 · w 24']],
    math: [MROPE, { name: 'Video token positions', tex: R`(t,h,w) = (15 + 2s,\ 15 + R,\ 15 + C)`, where: [['s,\\,R,\\,C', 'slice, block row, block column']], exTag: 'COMPUTED', ex: R`\text{car token: } (23, 23, 24);\quad \text{next text} = 37 + 1 = 38` }],
    tags: ['FROM REPORT §2.1.3', 'FROM CONFIG', 'CHECKED with get_rope_index', 'Deck ③ B5'] });
  set(range('dec', 36), {
    ch: { s: ['mix', 'causal mixing', 'inside a slice a video token sees only tokens above or left of it'], t: ['mix', 'slices meet, forward only', 'slice s reads slices 0…s−1, never later ones'], v: ['mix', 'text reads video', 'question and answer read every video token; video never reads the question'] },
    math: [QKV_L, MROPE, GQA, SWI_L] });
  set(range('kv', 36), {
    ch: { s: ['none', 'stored, not compressed', 'one key and one value per position'], t: ['none', 'grows with every token', '+36,864 bytes per token over all layers'], v: ['none', 'video and text alike', ''] },
    math: [KVB] });
  set('fnorm', { ch: { s: N0, t: N0, v: ['none', 'last position only', ''] }, math: [RMS] });
  set('lmhead', { ch: { s: N0, t: N0, v: ['comp', 'vector → vocabulary scores', 'reads the last position, which has gathered from everything before it'] }, math: [LOGIT] });
  set('logits', { ch: { s: N0, t: N0, v: N0 }, math: [LOGIT] });
  set('token', { ch: { s: N0, t: ['comp', 'appends one position', 'one more K and V column in all 36 layers'], v: ['comp', 'text out', 'boxes and IDs come out as digits'] },
    math: [{ name: 'Greedy decoding step', tex: R`\begin{aligned} y_{n+1} &= \arg\max_k\ \ell_k\\ e_{n+1} &= E_{[y_{n+1}]},\qquad \mathrm{pos}_{n+1} = \mathrm{pos}_n + 1\end{aligned}`, where: [] }] });

  /* ------------------------------------------------ cut-aways */
  set(['pm_brick', 'pm_flat'], { ch: { s: ['comp', 'brick of 14 × 14 × 3', ''], t: ['comp', 'two frames in one brick', 'the only time mixing on the vision side'], v: N0 },
    math: [{ name: 'Flatten order', tex: R`n = 392c + 196\tau + 14y + x`, where: [['c,\\,\\tau,\\,y,\\,x', 'colour, frame, row, column']] }] });
  set(['pm_w', 'pm_out'], { ch: { s: ['comp', 'brick → 1,280-vector', ''], t: ['comp', '÷2 learned blend', ''], v: N0 },
    math: [{ name: 'Split by frame', tex: R`z = \sum_{c}\big(W_{c,0}v_{c,0}+W_{c,1}v_{c,1}\big)`, where: [] }] });
  set('pm_rope', { ch: { s: ['comp', 'row and column as angles', ''], t: ['none', 'no time angle in the ViT', ''], v: N0 }, math: [ROPE2] });
  set(['vm_n1', 'vm_n2', 'mm_norm'], { ch: { s: ['none', 'per patch', ''], t: N0, v: N0 }, math: [RMS] });
  set('vm_qkv', { ch: { s: ['none', 'per patch', ''], t: N0, v: N0 }, math: [{ name: 'Fused q, k, v projection', tex: R`[q;k;v] = W_{qkv}x + b,\quad W_{qkv}\in\mathbb R^{3840\times1280}`, where: [['q,\\,k,\\,v', '16 heads × 80 each']] }] });
  set(['vm_Q', 'vm_K', 'vm_V'], { ch: { s: ['none', 'per patch', ''], t: N0, v: N0 } });
  set('vm_rope', { ch: { s: ['comp', 'adds row/column', ''], t: ['none', '', ''], v: N0 }, math: [ROPE2] });
  set('vm_attn', { ch: { s: ['mix', 'the only place patches mix', 'window or slice'], t: ['none', 'never across slices', ''], v: N0 }, math: [WATT] });
  set('vm_proj', { ch: { s: ['none', 'per patch', ''], t: N0, v: N0 }, math: [{ name: 'Output projection', tex: R`o = W_o[o^{(1)};\dots;o^{(16)}] + b_o,\quad W_o\in\mathbb R^{1280\times1280}`, where: [] }] });
  set(['vm_gate', 'vm_up', 'vm_silu', 'vm_down'], { ch: { s: ['none', 'per patch', 'the MLP never mixes patches'], t: N0, v: N0 }, math: [SWI_V] });
  set(['vm_add1', 'vm_add2', 'dm_add1', 'dm_add2'], { ch: { s: N0, t: N0, v: N0 }, math: [{ name: 'Residual add', tex: R`h \leftarrow h + f(\operatorname{RMSNorm}(h))`, where: [['f', 'attention or MLP']], exTag: 'MEANING', ex: R`\text{each sub-layer adds to the stream; nothing is overwritten}` }] });
  set(range('mm_in', 4).concat(['mm_cat', 'mm_l1', 'mm_gelu', 'mm_l2', 'mm_tok']), { ch: { s: ['comp', '÷4 tokens', '2 × 2 neighbours → 1'], t: N0, v: ['comp', 'decoder width', ''] }, math: [MERGE] });
  set(['dm_n1', 'dm_n2'], { ch: { s: ['none', 'per token', ''], t: N0, v: N0 }, math: [RMS] });
  set(['dm_q', 'dm_k', 'dm_v'], { ch: { s: ['none', 'per token', ''], t: N0, v: N0 }, math: [QKV_L] });
  set('dm_rope', { ch: { s: ['comp', 'h, w angles', ''], t: ['comp', 't angles', ''], v: N0 }, math: [MROPE] });
  set('dm_cache', { ch: { s: ['none', 'stored', ''], t: ['none', '+1 column per token', ''], v: N0 }, math: [{ name: 'Cache append (keys already rotated)', tex: R`K^{(\ell)} \leftarrow [K^{(\ell)};\ \tilde k_{n}],\qquad V^{(\ell)} \leftarrow [V^{(\ell)};\ v_{n}]`, where: [['\\tilde k_n', 'key of the new position after MRoPE']], exTag: 'MEANING', ex: R`\text{positions are baked into cached keys}` }, KVB] });
  set('dm_heads', { ch: { s: N0, t: N0, v: N0 }, math: [GQA] });
  set('dm_attn', { ch: { s: ['mix', 'causal', ''], t: ['mix', 'forward only', ''], v: ['mix', 'text reads video', ''] }, math: [GQA] });
  set('dm_o', { ch: { s: N0, t: N0, v: N0 }, math: [{ name: 'Output projection (no bias)', tex: R`o = W_o[o^{(0)};\dots;o^{(15)}],\quad W_o\in\mathbb R^{2048\times2048}`, where: [] }] });
  set(['dm_gate', 'dm_up', 'dm_silu', 'dm_down'], { ch: { s: ['none', 'per token', 'never mixes positions'], t: N0, v: N0 }, math: [SWI_L] });
  set(['om_vec', 'om_norm', 'om_E', 'om_logits', 'om_soft', 'om_tok'], { ch: { s: N0, t: N0, v: ['comp', 'last position → token', ''] }, math: [LOGIT] });

  /* ------------------------------------------------ chips on the main line (Tags) */
  chips([['t', 'TIME ÷15 · drop frames'], ['s', 'SPACE · resample']], V(5, 3.45, 0));
  chips([['t', 'TIME ÷2 · blend 2 frames'], ['s', 'SPACE 14×14 px → 1']], V(8, 3.85, 0));
  chips([['s', 'SPACE · mix (windows + 4 full)'], ['n', 'TIME · never across slices']], V(L.vitX(15.5), 4.35, 0));
  chips([['s', 'SPACE ÷4 · 2×2 → 1 token']], V(L.MX, 3.4, 0));
  chips([['v', 'VISION + TEXT · side by side']], V(L.SX, 3.6, 0));
  chips([['n', 'positions (t, h, w)']], V(L.RX, 2.6, 0));
  chips([['v', 'VISION ↔ TEXT · mix'], ['t', 'TIME · mix, forward only'], ['s', 'SPACE · causal mix']], V(L.decX(30), 4.65, 0));
  chips([['n', 'reads the last position']], V(L.OX + 3, 3.0, 0));

  /* ------------------------------------------------ the ledger */
  const k = (c, t) => `<span class="k ${c}">${t}</span>`;
  const rows = [
    ['Raw clip', '300 frames × 360 × 640 × 3', '207,360,000', '—', '—', '—'],
    ['Keep 20 frames', '20 × 360 × 640 × 3', '13,824,000', '—', k('t', '÷15') + 'drops 280 frames', '—'],
    ['Resize', '20 × 364 × 644 × 3', '14,064,960', k('s', '×1.017') + 'resample to 28-px multiples', '—', '—'],
    ['Normalize', 'same', '14,064,960', 'per pixel', 'per frame', '—'],
    ['Patchify', '11,960 × 1,176', '14,064,960', 'regroup 14 × 14', 'pairs of frames per row', '—'],
    ['Patch embed', '11,960 × 1,280', '15,308,800', k('s', '÷196') + 'one vector per 14 × 14 square', k('t', '÷2') + 'learned blend of the pair', '—'],
    ['32 vision blocks', '11,960 × 1,280', '15,308,800', k('s', 'mix') + 'windows / whole slice', 'none across slices', '—'],
    ['Merger', '2,990 × 2,048', '6,123,520', k('s', '÷4') + '2 × 2 → 1; 5,120 → 2,048', '—', k('v', 'width') + 'word-vector width'],
    ['Splice', '3,025 × 2,048', '6,195,200', '—', '—', k('v', 'join') + 'side by side, not mixed'],
    ['36 decoder layers', '3,025 × 2,048', '6,195,200', k('s', 'mix') + 'causal (raster order)', k('t', 'mix') + 'forward only, slices meet', k('v', 'mix') + 'question reads video'],
    ['KV cache', '36 layers × 3,025 × (2 × 2 × 128)', '55,756,800 (106.3 MiB)', 'stored', 'grows per token', 'both'],
    ['Output', '1 position → 151,936 logits', '151,936', '—', '—', 'reads the last position']
  ];
  document.getElementById('ledger').innerHTML = `<button class="x" data-closeledger="1">Close</button><h2>Compression ledger · the example clip</h2><p>Where the numbers shrink, and what gets mixed with what, stage by stage (640×360, 10 s, 30 fps, sampled at 2 fps). Blue = space, teal = time, orange = vision ↔ text. All counts are computed from the released config and the real preprocessing rules.</p>
<table><thead><tr><th>Stage</th><th>Shape</th><th>Numbers</th><th>Space</th><th>Time</th><th>Vision ↔ text</th></tr></thead><tbody>${rows.map(r => `<tr><td><b>${r[0]}</b></td><td class="n">${r[1]}</td><td class="n">${r[2]}</td><td>${r[3]}</td><td>${r[4]}</td><td>${r[5]}</td></tr>`).join('')}</tbody></table>
<p style="margin-top:10px">One video token = 28 × 28 px × 2 frames × 3 colours = 4,704 input numbers → 2,048 output numbers. Per second of this clip: 2 kept frames → 1 slice → 299 tokens → 11 MiB of KV cache.</p>`;

  /* ------------------------------------------------ intro card */
  const info = document.getElementById('info');
  if (info && !info.querySelector('h2 + p + .ch')) {
    info.innerHTML = `<p class="kick">QWEN2.5-VL-3B · THE WHOLE MODEL IN ONE LINE</p><h2>Left to right is the order data flows</h2><p>Video frames → sampler → patch embedding → 32 vision blocks → merger → splice with text → MRoPE positions → 36 decoder layers (each writing its yellow KV shelf) → final norm → output head → next token, which loops back. Below the line are cut-away views of what is inside each kind of block.</p><p><b>New: the zoom deck</b> floats above the line. It replays the input path at full resolution with this page's own clip: 300 raw frames → 20 kept → resized → normalised → one 2×2 block as its real 4 × 1,176 numbers → patch embedding → windows and 2D RoPE, then merger order → the exact prompt token ids → the embedding table → the spliced sequence → MRoPE positions → who can see whom in the decoder. Use the Deck ①②③ buttons.</p><p>Companion page: <a href="https://claude.ai/artifact/36G1tbgYNJQSXgtv4upjwG" target="_blank" rel="noopener">where a track's identity could live inside this model ↗</a></p><p><b>Tags</b> show, on each stage, whether it compresses or mixes space (blue), time (teal) or vision with text (orange); <b>Ledger</b> lists it all in one table; <b>Math</b> shows the named formulas in every card.</p><div class="acts"><button class="pri" data-walk="1">Walk the route ▸</button><button data-close="1">Hide</button></div>`;
  }
  L.refresh();
})();
