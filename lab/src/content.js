/* Lab content. {{name}} placeholders are filled with live numbers from the engine (your video settings).
   Tags: FROM REPORT = Qwen2.5-VL report (arXiv 2502.13923), FROM CONFIG = released config.json,
   FROM CODE = qwen-vl-utils 0.0.14 / transformers 5.24.1 / QwenLM fine-tune code, STANDARD = textbook background,
   ILLUSTRATIVE = invented example, NOT FIXED YET = open question. */
(function (root) {
  'use strict';
  const PARTS = [
    { id: 'A', name: 'Video in' }, { id: 'B', name: 'Inside the decoder' }, { id: 'C', name: 'Memory' },
    { id: 'D', name: 'Answers out' }, { id: 'E', name: 'Bridges' }
  ];

  const MODS = [
  /* ---------------------------------------------------------------- 01 */
  {
    id: 'map', num: '01', part: 'A', title: 'The whole route, end to end',
    take: 'Two networks glued by a small MLP: a vision encoder turns 2-frame slices into vectors, and a language model reads them as if they were words.',
    body: `
<p>Picture our running example: a {{dur}}-second street clip, {{W}}×{{H}} pixels, {{srcFps}} frames per second. Before the model can say anything about the red car, that clip has to become a list of vectors, the only thing a language model can read.</p>
<p>The route has eight stations. A <b>sampler</b> keeps {{n}} of the {{total}} frames. A <b>patch cutter</b> slices each pair of frames into 3D bricks of 2×14×14 pixels. The <b>vision encoder</b> (a 32-layer transformer, about 0.67 billion parameters with the merger) turns each brick into a 1,280-number vector. The <b>merger</b> squeezes every 2×2 group of neighbours into one 2,048-number token. Those video tokens are spliced into the chat text, given 3D positions, and pushed through the <b>decoder</b>: 36 identical layers that also write the <b>KV cache</b>, the model's running memory. Finally the <b>output head</b> turns the last vector into a score for each of 151,936 possible next tokens.</p>
<p>Tap any station to jump to its chapter. The numbers on the arrows are live: change the video in <i>Your video</i> and watch every shape downstream change with it.</p>`,
    steps: [
      ['Video file', 'The raw clip: {{total}} frames of {{W}}×{{H}}×3 numbers.'],
      ['Sample', 'Keep {{n}} frames at about {{fps}} fps, and resize each to {{rw}}×{{rh}}.'],
      ['Cut', 'Pairs of frames become {{patches}} bricks of 2×14×14 px.'],
      ['Encode', 'The vision encoder turns each brick into 1,280 numbers.'],
      ['Merge', 'Each 2×2 group of bricks becomes one 2,048-number token: {{vtok}} video tokens.'],
      ['Splice', 'Video tokens join the chat text: one sequence of {{seq}} vectors, each with (t, h, w) positions.'],
      ['Decode', '36 layers read the sequence; every layer stores keys and values in the KV cache ({{kv}}).'],
      ['Answer', 'The output head scores 151,936 tokens; one is picked, appended, and the loop repeats.']
    ],
    math: [
      { name: 'Qwen2.5-VL forward pass, as one composition', tex: String.raw`y_{t+1} \sim \operatorname{softmax}\!\Big(E\,\operatorname{RMSNorm}\big(\mathcal{D}_{36}\circ\cdots\circ\mathcal{D}_{1}\big(\big[\,E[\text{text}]\;;\;\mathcal{M}(\mathcal{V}(P(x)))\,\big]\big)_{t}\big)\Big)`,
        where: [['x', 'the sampled, resized video'], ['P', 'patch cutter (2×14×14 bricks)'], ['\\mathcal{V}', 'vision encoder, 32 blocks'], ['\\mathcal{M}', 'merger MLP (2×2 → 1)'], ['E', 'the 151,936 × 2,048 embedding table, also used as the output head (tied)'], ['\\mathcal{D}_\\ell', 'decoder layer ℓ (attention + MLP)'], ['y_{t+1}', 'the next token']],
        example: p => String.raw`\underbrace{${p.n}\times ${p.rh}\times ${p.rw}\times 3}_{\text{frames}} \to \underbrace{${fmt(p.patches)}\times 1176}_{\text{bricks}} \to \underbrace{${fmt(p.patches)}\times 1280}_{\mathcal{V}} \to \underbrace{${fmt(p.videoTokens)}\times 2048}_{\mathcal{M}}` }
    ],
    tags: ['FROM REPORT §2.1', 'FROM CONFIG', 'COMPUTED from config', 'ILLUSTRATIVE scene'],
    say: 'The whole model is two networks glued together. A vision encoder turns pairs of video frames into vectors, a small merger squeezes them, and a 36-layer language model reads them like words, writing its running memory, the KV cache, as it goes.'
  },
  /* ---------------------------------------------------------------- 02 */
  {
    id: 'patches', num: '02', part: 'A', title: 'Pixels to patches: the first squeeze',
    take: 'Time is squeezed twice (sampling, then pairing frames) and space is cut into 14×14 bricks. One brick holds 2 frames × 14 × 14 pixels × 3 colours = 1,176 numbers.',
    body: `
<p><b>Sampling.</b> The model never sees all {{total}} frames. The video loader (qwen-vl-utils) keeps about {{fps}} frames per second, rounded so the count is even: here {{n}} frames, spaced evenly from the first frame to the last. The real rate becomes {{sfps}} fps. There are hard limits: at least 4 frames, at most 768.</p>
<p><b>Resizing.</b> Every frame is resized so both sides are multiples of 28 (two 14-pixel patches). There is also a pixel budget per frame: between 128 and 768 tokens' worth of pixels, and shrinking further if the clip has many frames. Your {{W}}×{{H}} frames become <b>{{rw}}×{{rh}}</b>. This is where an HD video quietly loses resolution: any frame bigger than 768 tokens' worth (602,112 pixels) is shrunk to fit.</p>
<p><b>Pairing.</b> Two consecutive sampled frames are glued into one <i>temporal patch</i>, so {{n}} frames become {{gT}} slices, each covering {{sps}} s of video. The report says this "significantly" cuts the number of tokens. The catch: inside a pair, the two moments are fused at the very first layer.</p>
<p><b>Cutting.</b> Each slice is cut into a {{gH}}×{{gW}} grid of 14×14 bricks: {{pSlice}} per slice, {{patches}} in total. Each brick is unrolled into 1,176 numbers and multiplied by one learned matrix (a 3D convolution with kernel 2×14×14, no bias) to give a <b>1,280-number vector</b>. That vector is the brick's first description of itself.</p>`,
    steps: [
      ['Sample', 'Keep {{n}} of {{total}} frames, evenly spaced (about {{fps}} fps).'],
      ['Pair', 'Glue frames two by two: {{gT}} slices, {{sps}} s each.'],
      ['Resize', '{{W}}×{{H}} becomes {{rw}}×{{rh}}, multiples of 28, within the pixel budget.'],
      ['Cut', 'A {{gH}}×{{gW}} grid of 14×14 bricks per slice. Tap a brick.'],
      ['Embed', '2×3×14×14 = 1,176 numbers × one 1,280×1,176 matrix = a 1,280-number vector.']
    ],
    math: [
      { name: 'Frame-count rule (qwen-vl-utils smart_nframes)', tex: String.raw`n=\operatorname{floor}_2\!\Big(\min\big(\max(\tfrac{N}{f_{\text{src}}}\,f,\;4),\;\min(768,N)\big)\Big)`,
        where: [['N', 'frames in the source video'], ['f_{\\text{src}}', 'source frame rate'], ['f', 'requested sampling rate (default 2 fps)'], ['\\operatorname{floor}_2', 'round down to an even number']],
        example: p => String.raw`n=\operatorname{floor}_2\!\big(\min(\max(\tfrac{${p.totalFrames}}{${p.srcFps}}\cdot ${p.fps},4),${Math.min(768, p.totalFrames)})\big)=${p.nframes}` },
      { name: 'Smart resize (pixel budget per frame)', tex: String.raw`(\hat h,\hat w)=28\cdot\operatorname{round}\!\big(\tfrac{h}{28}\big),\,28\cdot\operatorname{round}\!\big(\tfrac{w}{28}\big)\quad\text{then, if }\hat h\hat w>P_{\max}:\;\hat h=28\big\lfloor \tfrac{h}{28\beta}\big\rfloor,\;\beta=\sqrt{\tfrac{hw}{P_{\max}}}`,
        where: [['h, w', 'original height and width'], ['P_{\\max}', '\\max(\\min(768\\cdot 28^2,\\; 0.9\\cdot 128000\\cdot 28^2 \\cdot 2/n),\\, 1.05\\cdot 128\\cdot 28^2)'], ['\\beta', 'shrink factor that brings the area under the budget']],
        example: p => String.raw`${p.width}\times${p.height}\;\to\;${p.rw}\times${p.rh}\quad(P_{\max}=${fmt(Math.round(p.maxPixels))})` },
      { name: 'Patch embedding (a 3D convolution is one matrix multiply)', tex: String.raw`z_p = W_{pe}\,\operatorname{vec}(x_p),\qquad W_{pe}\in\mathbb{R}^{1280\times 1176},\;x_p\in\mathbb{R}^{3\times 2\times 14\times 14}`,
        where: [['x_p', 'one brick: 3 colours × 2 frames × 14 × 14 pixels'], ['\\operatorname{vec}', 'unroll into a column of 1,176 numbers'], ['W_{pe}', 'the learned patch-embedding weights (no bias)'], ['z_p', 'the brick\'s 1,280-number vector']],
        example: p => String.raw`${p.gT}\times${p.gH}\times${p.gW}=${fmt(p.patches)}\text{ bricks}\;\Rightarrow\;Z\in\mathbb{R}^{${fmt(p.patches)}\times 1280}` }
    ],
    tags: ['FROM CODE qwen-vl-utils 0.0.14', 'FROM REPORT §2.1.1', 'FROM CONFIG', 'ILLUSTRATIVE scene'],
    say: 'Time is squeezed twice: first by keeping about two frames per second, then by gluing frames into pairs. Space is cut into fourteen-by-fourteen pixel bricks. Each brick, two frames deep, is 1,176 numbers, and one learned matrix turns it into a 1,280-number vector.'
  },
  /* ---------------------------------------------------------------- 03 */
  {
    id: 'vit', num: '03', part: 'A', title: 'The vision encoder: 32 blocks, mostly local',
    take: 'Most blocks only let a brick look inside its own 8×8-brick window. Four blocks look across the whole slice. No block ever looks at another slice.',
    body: `
<p>The vision encoder (ViT, vision transformer) is a stack of 32 identical blocks. Each brick vector goes in at 1,280 numbers and comes out at 1,280 numbers; what changes is what those numbers <i>mean</i>. Each block does two things: <b>attention</b>, where every brick gathers information from other bricks, and an <b>MLP</b> (a small two-layer network applied to each brick on its own, here SwiGLU, 1,280 → 3,420 → 1,280). Both are wrapped in RMSNorm (a rescaling step) and added back to the brick's vector.</p>
<p><b>Window attention.</b> Attention over N bricks costs about N² comparisons. A slice here has {{pSlice}} bricks, so full attention would be {{full}} pairs. Instead, 28 of the 32 blocks split the slice into windows of 112×112 pixels (8×8 bricks) and only compare bricks inside the same window: {{win}} windows, {{wpairs}} pairs, about {{ratio}}× cheaper. Windows at the right and bottom edges are simply smaller, with no padding.</p>
<p><b>Full attention, four times.</b> Blocks 7, 15, 23 and 31 (counting from 0) let every brick see every other brick in the slice. That is how the left of the frame learns about the right.</p>
<p><b>The wall between slices.</b> Even the full-attention blocks stop at the edge of one temporal slice: the code gives each slice its own attention segment. So the vision encoder never compares slice 0 with slice 1. The only mixing of time on the vision side is the 2-frame fusion inside each brick. <b>Everything about motion and identity across slices has to be worked out later, inside the language model.</b></p>
<p>Positions here are 2D rotary (2D RoPE): each brick's query and key vectors are rotated by angles set by its row and column, so attention scores depend on relative position.</p>`,
    steps: [
      ['Bricks in', '{{pSlice}} vectors of 1,280 numbers per slice enter block 0.'],
      ['One block', 'RMSNorm → attention (16 heads × 80) → add; RMSNorm → SwiGLU MLP → add.'],
      ['Windows', 'Blocks 0–6, 8–14, 16–22, 24–30: attention only inside 8×8-brick windows. Tap a brick.'],
      ['Full', 'Blocks 7, 15, 23, 31: attention across the whole slice.'],
      ['Wall', 'No block attends across slices. Time is the language model\'s job.']
    ],
    math: [
      { name: 'Scaled dot-product attention with a window mask', tex: String.raw`\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\Big(\frac{QK^{\top}}{\sqrt{80}}+M\Big)V,\qquad M_{ij}=\begin{cases}0 & i,j\text{ in the same window}\\ -\infty & \text{otherwise}\end{cases}`,
        where: [['Q,K,V', 'queries, keys and values: three projections of the brick vectors (one per head, 80 numbers each)'], ['\\sqrt{80}', 'scaling by the square root of the head size'], ['M', 'the mask; in full-attention blocks "same window" becomes "same slice"']],
        example: p => String.raw`\text{full: }${fmt(p.gridH * p.gridW)}^2=${fmt((p.gridH * p.gridW) ** 2)}\quad\text{windowed: }\textstyle\sum_w n_w^2=${fmt(window.Engine ? window.Engine.vitCost(p).windowPairs : 0)}` },
      { name: 'Block update (pre-norm residual)', tex: String.raw`z \leftarrow z+\operatorname{Attn}(\operatorname{RMSNorm}(z)),\qquad z\leftarrow z+W_3\big(\operatorname{SiLU}(W_1 z)\odot W_2 z\big)`,
        where: [['z', 'a brick vector, 1,280 numbers'], ['W_1, W_2', '1,280 → 3,420 (gate and up)'], ['W_3', '3,420 → 1,280 (down)'], ['\\odot', 'element-wise product']],
        example: () => String.raw`\text{per block: }19{,}702{,}200\text{ parameters}\times 32=630{,}470{,}400` }
    ],
    tags: ['FROM REPORT §2.1.1', 'FROM CONFIG', 'FROM CODE transformers 5.24.1 (cu_seqlens per slice)', 'COMPUTED'],
    say: 'The vision encoder has thirty-two blocks. Most of them only let a brick look inside its own window of eight by eight bricks; four of them look across the whole slice. None of them ever looks at another time slice, so motion and identity across time are left to the language model.'
  },
  /* ---------------------------------------------------------------- 04 */
  {
    id: 'merger', num: '04', part: 'A', title: 'The merger: four bricks become one token',
    take: 'Every 2×2 group of neighbouring bricks is concatenated (4 × 1,280 = 5,120) and pushed through a two-layer MLP into one 2,048-number token, the same width as a word.',
    body: `
<p>After the last vision block, each slice still has {{pSlice}} brick vectors. The language model would choke on that many, so the <b>merger</b> compresses 4 to 1. The patch order was arranged at the very start so that every 2×2 group of neighbours sits next to each other in memory; the merger just normalises each 1,280-number vector (RMSNorm), lays the four side by side into 5,120 numbers, and runs a two-layer MLP: 5,120 → 5,120 → GELU → 2,048.</p>
<p>So one LLM token stands for a <b>28×28-pixel square, two frames deep</b>. In our clip that is a {{lH}}×{{lW}} grid per slice, {{tSlice}} tokens per slice, {{vtok}} video tokens in total. A 124-pixel-wide car covers roughly 5 by 2 of these squares, more when it straddles a border.</p>
<p>The funnel on the left shows how much each stage keeps. Notice the last row: once a token enters the decoder, each of the 36 layers stores 512 numbers for it in the KV cache (2 heads × 128 for keys, the same for values), so the cache holds <b>18,432 numbers per token, 9× more than the 2,048 that went in</b>. The cache, not the input, is the expensive part.</p>`,
    steps: [
      ['Group', '2×2 neighbouring bricks are adjacent in memory (the processor ordered them that way). Tap a group.'],
      ['Concatenate', 'RMSNorm each of the four 1,280-vectors, then lay them side by side: 5,120 numbers.'],
      ['MLP', 'Linear 5,120 → 5,120, GELU, Linear 5,120 → 2,048.'],
      ['Token grid', 'A {{lH}}×{{lW}} grid per slice: {{tSlice}} tokens, each covering 28×28 px × 2 frames.'],
      ['Funnel', 'From {{raw}} raw numbers to {{vtok}} tokens, and what the cache then costs.']
    ],
    math: [
      { name: 'Vision–language merger (2-layer MLP)', tex: String.raw`v = W_2\,\operatorname{GELU}\!\big(W_1\,[\hat z_1;\hat z_2;\hat z_3;\hat z_4]+b_1\big)+b_2,\qquad \hat z_i=\operatorname{RMSNorm}(z_i)`,
        where: [['z_1..z_4', 'the four neighbouring brick vectors (1,280 each)'], ['[\\,;\\,]', 'concatenation into 5,120 numbers'], ['W_1', '5,120 × 5,120'], ['W_2', '2,048 × 5,120'], ['v', 'one LLM token, 2,048 numbers']],
        example: p => String.raw`${fmt(p.patches)}\times1280\;\xrightarrow{\;\div 4\;}\;${fmt(p.videoTokens)}\times 2048` }
    ],
    tags: ['FROM REPORT §2.1', 'FROM CODE transformers 5.24.1 (PatchMerger)', 'COMPUTED'],
    say: 'The merger takes every two-by-two group of neighbouring bricks, lays their four vectors side by side, and squeezes them through a small two-layer network into one token of 2,048 numbers, the same width as a word. One token now stands for a 28-pixel square, two frames deep.'
  },
  /* ---------------------------------------------------------------- 05 */
  {
    id: 'splice', num: '05', part: 'A', title: 'Joining video and text into one sequence',
    take: 'The chat template has one <|video_pad|> placeholder. It is expanded into one placeholder per video token, and the decoder\'s input is built by overwriting those rows with the merger\'s vectors.',
    body: `
<p>The language model only ever sees one thing: a list of 2,048-number vectors, one per position. For text, the vector comes from the <b>embedding table</b>, a learned 151,936 × 2,048 matrix: token id 5,000 simply means "take row 5,000". This table is a weight: it never changes during inference.</p>
<p>The chat template wraps the video in special tokens: <code>&lt;|vision_start|&gt;&lt;|video_pad|&gt;&lt;|vision_end|&gt;</code>. Before tokenising, the processor repeats <code>&lt;|video_pad|&gt;</code> once per video token, {{vtok}} times. Then the model looks up rows for every token (the video pads get a placeholder row too) and <b>scatters</b> the merger's vectors into exactly the positions marked as video. Text rows and video rows now sit in one {{seq}} × 2,048 matrix, and from here on the decoder treats them the same way.</p>
<p>That is the key point for our purposes: inside the decoder, there is no "video module". A video token is just a position whose starting vector came from the merger instead of the table. Only its <b>position</b> (next chapter) is still special.</p>
<p>The text token counts in this chapter (system prompt and question) are approximate, because the exact Qwen tokenizer isn't loaded on this page. Special tokens are always exactly one token each. The real-tensors notebook prints the exact counts.</p>`,
    steps: [
      ['Template', 'System prompt, user turn, one <|video_pad|> between <|vision_start|> and <|vision_end|>, question, assistant turn.'],
      ['Expand', 'The single <|video_pad|> becomes {{vtok}} placeholders, one per video token.'],
      ['Look up', 'Every token id picks its row of the 151,936 × 2,048 embedding table.'],
      ['Scatter', 'Rows at video positions are overwritten with the merger\'s {{vtok}} vectors, in slice → row → column order.'],
      ['One sequence', '{{seq}} vectors × 2,048: the decoder\'s input. Tap any token.']
    ],
    math: [
      { name: 'Input embedding splice', tex: String.raw`h^{(0)}_i=\begin{cases}E[\,\mathrm{id}_i\,] & \text{text or special token}\\[2pt] v_{\,j(i)} & \text{video placeholder}\end{cases}\qquad h^{(0)}\in\mathbb{R}^{N\times 2048}`,
        where: [['E', 'embedding table, 151,936 × 2,048 (a weight)'], ['\\mathrm{id}_i', 'token id at position i'], ['v_{j(i)}', 'the j-th merger output, j counting video positions in order'], ['N', 'sequence length']],
        example: p => String.raw`N=${p.textBefore}+1+${fmt(p.videoTokens)}+1+${p.textAfter}=${fmt(p.seqLen)}\quad(\text{text counts }\approx)` }
    ],
    tags: ['FROM CODE transformers 5.24.1 (processor, masked scatter)', 'FROM CONFIG (special token ids)', 'ILLUSTRATIVE prompt; text counts approximate'],
    say: 'The language model only sees a list of vectors. Text tokens look up their rows in the embedding table. The one video placeholder is expanded into one slot per video token, and those slots are overwritten with the merger\'s vectors. After that, the decoder treats video and text the same way; only their positions differ.'
  },
  /* ---------------------------------------------------------------- 06 */
  {
    id: 'mrope', num: '06', part: 'A', title: 'MRoPE: positions in time, height and width',
    take: 'Every token gets three position numbers (t, h, w). Text has t = h = w. Video t counts half-seconds of real time, so the model can feel the pace of events.',
    body: `
<p>Attention by itself has no sense of order: it compares vectors, not places. Positions are injected with <b>RoPE</b> (rotary position embedding): each query and key vector of 128 numbers is treated as 64 little 2D dials, and dial j is turned by an angle proportional to the token's position. When a query and a key are compared, only the <i>difference</i> of their angles survives, so attention can tell "how far apart" without being told where it is.</p>
<p><b>Three axes.</b> Qwen2.5-VL's MRoPE (multimodal RoPE) splits the 64 dials into three groups: dials 0–15 turn with time t, dials 16–39 with height h, dials 40–63 with width w. For text, all three positions are equal, so it is ordinary 1D RoPE. For a video token in slice k, row r, column c: h and w are the row and column in the merged grid (plus an offset), and t is set by <b>absolute time</b>.</p>
<p><b>Absolute time.</b> t advances by <code>2 × seconds-per-slice</code> for each slice, so one position unit is half a second: at 2 fps a slice is 1 s and t steps by 2; at 1 fps it steps by 4; at 4 fps by 1. Here each slice is {{sps}} s, so t goes 0, …, {{tlast}} (plus the offset). Change the fps above: the t numbers stay locked to the seconds ruler. The report's point is that the <i>gaps</i> between t values carry the tempo.</p>
<p><b>Position budget.</b> The video block uses positions only up to max(t, h, w), not one per token. In the official training code, the next text token starts at that max + 1: here position {{next}}, after {{vtok}} video tokens. <b>Version warning:</b> transformers 5.24.1 rewrote this and advances by max(h, w)/2 only, giving {{nextTf}}. For short clips the two agree; for long ones they don't. We ran 5.24.1 on a tiny Qwen2.5-VL with a 24-slice video: the first text token after the video got position 34, where the official rule gives 59, so the question's positions overlapped the late slices' t values. Keep this in mind for your cache-eviction work, because every cached key already has its rotation baked in.</p>
<p>Notice which dials time gets: dials 0–15 are the <b>fastest-spinning</b> ones. Qwen3-VL later called this split "imbalanced" and interleaved the axes (chapter 12).</p>`,
    steps: [
      ['Text', 'Text tokens: t = h = w = their index. Plain 1D RoPE.'],
      ['Video axes', 'A video token in slice k, row r, column c gets (t_k, r, c) + offset.'],
      ['Real time', 't = 2 × seconds: the gaps carry tempo. Try changing the fps.'],
      ['Dials', '64 dials per head: 0–15 turn with t, 16–39 with h, 40–63 with w. Tap a token.'],
      ['Budget', 'The next text position is max(t, h, w) + 1 = {{next}} (official code).']
    ],
    math: [
      { name: 'RoPE rotation of one dial', tex: String.raw`\begin{gathered}\begin{pmatrix}q'_{j}\\ q'_{j+64}\end{pmatrix}=\begin{pmatrix}\cos p\theta_j & -\sin p\theta_j\\ \sin p\theta_j & \cos p\theta_j\end{pmatrix}\begin{pmatrix}q_{j}\\ q_{j+64}\end{pmatrix}\\[4pt] \theta_j=\big(10^{6}\big)^{-2j/128}\end{gathered}`,
        where: [['j', 'dial index, 0…63 (dimension j is paired with j+64 in this implementation)'], ['p', 'the position on this dial\'s axis (t, h or w)'], ['\\theta_j', 'dial speed; 10^6 is rope_theta']],
        example: () => String.raw`\theta_0=1,\quad \theta_{16}\approx ${(Math.pow(1e6, -32 / 128)).toFixed(3)},\quad \theta_{63}\approx ${Math.pow(1e6, -126 / 128).toExponential(1).replace('e', '\\times10^{') + '}'}` },
      { name: 'Relative-position property', tex: String.raw`\big\langle R(m\theta)\,q,\;R(n\theta)\,k\big\rangle=\big\langle q,\;R\big((n-m)\theta\big)\,k\big\rangle`,
        where: [['R(\\cdot)', 'rotation by an angle'], ['m, n', 'positions of query and key'], ['', 'so a score depends only on the offset n − m']],
        example: () => String.raw`\text{offset }2\text{ on the t-axis}=1\text{ second apart}` },
      { name: 'MRoPE position of a video token (absolute time)', tex: String.raw`(t,h,w)=\Big(\big\lfloor k\cdot \tfrac{2}{f_s}\cdot 2\big\rfloor,\;r,\;c\Big)+s_0`,
        where: [['k', 'slice index'], ['f_s', 'actual sampling rate (2 frames per slice, so a slice lasts 2/f_s seconds)'], ['2', 'tokens_per_second in the config'], ['r, c', 'row and column in the merged grid'], ['s_0', 'start offset (position after <|vision_start|>)']],
        example: p => String.raw`f_s=${p.sampleFps.toFixed(2)}\;\Rightarrow\;t\in\{${p.tPos.slice(0, 5).join(',')}${p.tPos.length > 5 ? ',\\dots,' + p.tPos[p.tPos.length - 1] : ''}\}+${p.start}` }
    ],
    tags: ['FROM REPORT §2.1.2–2.1.3', 'FROM CONFIG (mrope_section 16/24/24, tokens_per_second 2)', 'FROM CODE QwenLM rope2d.py; transformers 5.24.1', 'STANDARD (RoPE)'],
    say: 'Every token gets three position numbers: time, height and width. Text has all three equal. For video, time counts half-seconds of real time, so the gaps carry the tempo. The positions are applied by rotating sixty-four little dials in each query and key, and the first sixteen, the fastest ones, belong to time.'
  },
  /* ---------------------------------------------------------------- 07 */
  {
    id: 'layer', num: '07', part: 'B', title: 'One decoder layer under a microscope',
    take: 'Each layer reads the residual stream, lets every token pull information from earlier tokens (attention), processes each token on its own (MLP), and adds both results back.',
    body: `
<p>Think of each position's 2,048-number vector as a <b>shared whiteboard</b> (the residual stream). A layer never erases it: it reads a normalised copy, computes something, and <b>adds</b> its result on top. 36 layers, 36 rounds of additions.</p>
<p><b>Attention</b> is the only place where tokens talk to each other. From the normalised vector, three projections are made: a <b>query</b> (16 heads × 128 numbers: "what am I looking for?"), a <b>key</b> and a <b>value</b> (only 2 heads × 128 each: "what do I contain?" and "what do I hand over?"). Query and key are rotated by MRoPE. Each head scores its query against the keys of all <i>earlier</i> positions (a causal mask hides the future), softmaxes the scores into weights, and takes the weighted sum of values. The 16 head outputs are concatenated and projected back to 2,048 by the output matrix.</p>
<p><b>Grouped-query attention (GQA).</b> 16 query heads share 2 key/value heads: heads 0–7 read KV head 0, heads 8–15 read KV head 1. This is why the KV cache is small: 2 × 128 numbers per token per layer for keys, not 16 × 128. Attention costs about {{attnP}} parameters per layer.</p>
<p><b>The MLP</b> then works on each position separately: a SwiGLU network 2,048 → 11,008 → 2,048, about {{mlpP}} parameters per layer, almost 7× the attention. A common reading (STANDARD, from interpretability work on language models) is that attention moves information between positions and the MLP stores and applies knowledge at each position.</p>`,
    steps: [
      ['Read', 'RMSNorm makes a rescaled copy of each token\'s 2,048-vector.'],
      ['Project', 'Q: 2,048 → 16×128. K, V: 2,048 → 2×128 each (with bias).'],
      ['Rotate', 'MRoPE turns the dials of Q and K by each token\'s (t, h, w).'],
      ['Score', 'Each head: q·k / √128 against every earlier key; future keys masked.'],
      ['Mix', 'Softmax → weights → weighted sum of values; concatenate 16 heads → o_proj.'],
      ['Write', 'Add the attention result to the residual stream.'],
      ['MLP', 'RMSNorm → SwiGLU 2,048 → 11,008 → 2,048 → add.']
    ],
    math: [
      { name: 'RMSNorm', tex: String.raw`\operatorname{RMSNorm}(x)=\frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}\odot g`,
        where: [['x', 'one token\'s vector, d = 2,048'], ['\\epsilon', '10^{-6}'], ['g', 'learned per-dimension gain']], example: () => String.raw`d=2048,\;\epsilon=10^{-6}` },
      { name: 'Causal grouped-query attention (head h)', tex: String.raw`o^{h}_i=\sum_{j\le i}\operatorname{softmax}_j\!\Big(\frac{q^{h\top}_i\,k^{g(h)}_j}{\sqrt{128}}\Big)\,v^{g(h)}_j,\qquad g(h)=\big\lfloor h/8\big\rfloor`,
        where: [['q_i^h', 'query of token i, head h (after MRoPE)'], ['k_j^{g}, v_j^{g}', 'key and value of token j in KV group g (2 groups)'], ['j\\le i', 'causal: only earlier tokens and itself']],
        example: () => String.raw`16\text{ query heads}\;\to\;2\text{ KV heads}:\;8\text{ queries share each key/value}` },
      { name: 'SwiGLU MLP', tex: String.raw`\operatorname{MLP}(x)=W_d\big(\operatorname{SiLU}(W_g x)\odot W_u x\big),\qquad \operatorname{SiLU}(a)=a\,\sigma(a)`,
        where: [['W_g, W_u', '2,048 → 11,008 (gate, up)'], ['W_d', '11,008 → 2,048 (down)'], ['\\odot', 'element-wise product']],
        example: () => String.raw`3\times2048\times11008=67{,}633{,}152\text{ parameters}` },
      { name: 'Residual stream update (pre-norm)', tex: String.raw`h'=h+\operatorname{Attn}(\operatorname{RMSNorm}(h)),\qquad h^{\text{out}}=h'+\operatorname{MLP}(\operatorname{RMSNorm}(h'))`,
        where: [['h', 'the residual stream at this layer']], example: () => String.raw`77{,}076{,}992\text{ parameters per layer}\times 36` }
    ],
    tags: ['FROM CONFIG', 'FROM CODE transformers 5.24.1 (Qwen2_5_VLDecoderLayer)', 'COMPUTED', 'STANDARD'],
    say: 'Each decoder layer reads the residual stream, lets every token pull information from earlier tokens through attention, processes each token on its own with the MLP, and adds both results back. Sixteen query heads share only two key-value heads, and that is why the cache stays small.'
  },
  /* ---------------------------------------------------------------- 08 */
  {
    id: 'stack', num: '08', part: 'B', title: 'The stack: 36 rounds of read, think, add',
    take: 'Depth is where meaning builds up. Information moves sideways only through attention, and upward only through the residual stream.',
    body: `
<p>Stack 36 of those layers and you have the decoder: about 3.09 billion parameters, 311 million of them in the shared embedding table. The picture to hold in your head is a grid: <b>positions run left to right, layers run bottom to top</b>. Each cell is one token's 2,048-vector at one depth.</p>
<p>Information can move in exactly two directions. <b>Up</b>: from layer ℓ to ℓ+1 in the same column, through the residual stream. <b>Sideways</b>: from an earlier column to a later one, only through attention, by a later token's query matching an earlier token's key. Nothing moves backwards in time.</p>
<p>What lives at which depth? For Qwen2.5-VL itself this page has no measurements, so treat these as hypotheses (NOT FIXED YET): studies of LLaVA-style models report that object information in visual tokens is most decodable in middle layers, and that late layers mostly shape the next-token choice. The <b>logit lens</b> is the classic way to peek: take a middle layer's vector, apply the final norm and the output head early, and see which token it would already predict. The real-tensors page runs exactly this on your clip.</p>`,
    steps: [
      ['Grid', 'Columns = positions, rows = 36 layers. Each cell is one 2,048-vector.'],
      ['Up', 'The residual stream carries each column upward, layer by layer.'],
      ['Sideways', 'Attention is the only sideways path: later columns read earlier ones.'],
      ['Depth', 'Pick a layer: a hypothesis of what tends to live there (not measured here).'],
      ['Lens', 'Logit lens: decode a middle layer early to see the forming answer.']
    ],
    math: [
      { name: 'Layer stack', tex: String.raw`h^{(\ell)}=h^{(\ell-1)}+a^{(\ell)}\big(h^{(\ell-1)}\big)+m^{(\ell)}\big(h^{(\ell-1)}+a^{(\ell)}\big),\qquad \ell=1,\dots,36`,
        where: [['a^{(\\ell)}', 'attention sublayer (reads earlier positions)'], ['m^{(\\ell)}', 'MLP sublayer (this position only)']], example: () => String.raw`h^{(36)}=h^{(0)}+\textstyle\sum_{\ell=1}^{36}\big(a^{(\ell)}+m^{(\ell)}\big)` },
      { name: 'Logit lens', tex: String.raw`\operatorname{logits}^{(\ell)}=E\;\operatorname{RMSNorm}_{\text{final}}\big(h^{(\ell)}\big)\in\mathbb{R}^{151936}`,
        where: [['E', 'the (tied) embedding table used as output head'], ['h^{(\\ell)}', 'residual stream after layer ℓ']], example: () => String.raw`\ell=18:\;\text{top token}\approx?\;\text{(measured in the real-tensors page)}` }
    ],
    tags: ['FROM CONFIG', 'COMPUTED', 'STANDARD (logit lens)', 'NOT FIXED YET (depth roles for Qwen2.5-VL)'],
    say: 'Stack thirty-six layers and picture a grid: positions run left to right, layers bottom to top. Information moves up through the residual stream and sideways only through attention, from earlier positions to later ones.'
  },
  /* ---------------------------------------------------------------- 09 */
  {
    id: 'kv', num: '09', part: 'C', title: 'The KV cache: everything the future can see of the past',
    take: 'A later token can only touch an earlier one by comparing its query with the earlier key and reading the earlier value. So keys and values, per layer, are the model\'s entire memory of the past.',
    body: `
<p>Look again at the layer: the only place a token reads another token is attention, and from the earlier token it uses exactly two things: its <b>key</b> (to be found) and its <b>value</b> (what it hands over). Not its query, not its MLP output, not its residual vector. So if you keep every earlier token's keys and values at every layer, you never need to recompute the past. That store is the <b>KV cache</b>.</p>
<p><b>Prefill.</b> The whole prompt ({{seq}} tokens, mostly video) goes through all 36 layers at once, and each layer writes its keys and values for every position. <b>Decode.</b> Then the model generates one token at a time: the new token runs through the 36 layers alone, appends one column of K and V to every layer, and reads all the columns before it. Each new token costs one more column; each step reads the whole cache.</p>
<p><b>How big?</b> Per token: 36 layers × (K + V) × 2 heads × 128 numbers × 2 bytes = <b>36,864 bytes (36 KiB)</b>. For your clip: {{seq}} tokens → <b>{{kv}}</b>, next to {{weights}} of weights. Drag the duration: every second of video at these settings adds {{perSec}} of cache.</p>
<p><b>What makes it different from everything else.</b> Weights (including the embedding table) are fixed and shared by all inputs. Hidden states (the residual stream) exist for one layer's computation and are then thrown away. The KV cache is <i>per sequence</i>, <i>per layer</i> and <i>kept</i>. Keys are stored <b>after</b> the MRoPE rotation, so each cached key carries its position with it. That is why simply deleting old video tokens from the middle of the cache is not free: the remaining keys keep their old positions.</p>
<p>One more detail that matters for your memory idea: a cached key or value is not the token's full 2,048-number state. It is a 256-number projection of it, per layer. Whatever is not in those projections is gone for good once the token's hidden states are discarded.</p>`,
    steps: [
      ['Why K and V', 'Later tokens use only an earlier token\'s key and value, at every layer.'],
      ['Prefill', 'All {{seq}} prompt tokens write K and V into all 36 layers at once.'],
      ['Decode', 'Each new token appends one column to every layer and reads all earlier columns.'],
      ['Size', '36,864 bytes per token → {{kv}} for this prompt.'],
      ['Not kept', 'Queries, MLP outputs, residual vectors and all vision-encoder activations are discarded.']
    ],
    math: [
      { name: 'KV cache size', tex: String.raw`M_{KV}=2\cdot L\cdot n_{kv}\cdot d_h\cdot b\cdot N`,
        where: [['2', 'keys and values'], ['L', 'decoder layers (36)'], ['n_{kv}', 'KV heads (2)'], ['d_h', 'head size (128)'], ['b', 'bytes per number (2 in bf16)'], ['N', 'tokens in the cache']],
        example: p => String.raw`2\cdot36\cdot2\cdot128\cdot2\cdot${fmt(p.seqLen)}=${fmt(p.kvBytes)}\text{ B}\approx${(p.kvBytes / 2 ** 20).toFixed(1)}\text{ MiB}` },
      { name: 'Decode-step attention over the cache', tex: String.raw`o_t=\sum_{s\le t}\alpha_{ts}\,v_s,\qquad \alpha_{ts}=\frac{\exp\!\big(q_t^{\top}k_s/\sqrt{d_h}\big)}{\sum_{s'\le t}\exp\!\big(q_t^{\top}k_{s'}/\sqrt{d_h}\big)}`,
        where: [['q_t', 'the new token\'s query (computed now, never stored)'], ['k_s, v_s', 'cached key and value of position s'], ['\\alpha_{ts}', 'attention weight']], example: p => String.raw`\text{each decode step reads }${fmt(p.seqLen)}\text{ keys per head per layer}` }
    ],
    tags: ['FROM CONFIG', 'FROM CODE transformers 5.24.1 (cache.update after RoPE)', 'COMPUTED', 'STANDARD'],
    say: 'A later token can only reach an earlier one by comparing its query with the earlier key and reading the earlier value. So the keys and values of every layer are the model\'s whole memory of the past. Here that is thirty-six kilobytes per token, with positions already baked into the keys.'
  },
  /* ---------------------------------------------------------------- 10 */
  {
    id: 'output', num: '10', part: 'D', title: 'From the last vector to a word',
    take: 'The last position\'s vector is compared with every row of the embedding table (the same table used at the input). The best-scoring token is written, appended, and becomes the next input.',
    body: `
<p>After layer 36, only the <b>last position</b> matters for the next token. Its vector is normalised one last time and multiplied by the embedding table (3B ties input and output: the same 151,936 × 2,048 matrix is used both ways). That gives 151,936 scores, the <b>logits</b>: one per token in the vocabulary. Softmax turns them into probabilities, and the decoder picks one (greedy picks the top; sampling draws at random).</p>
<p>The picked token is appended to the sequence, runs through the 36 layers as a single new position, adds its column to the KV cache, and the loop repeats until <code>&lt;|im_end|&gt;</code>. Every output token is one full pass of the decoder.</p>
<p><b>Boxes are text.</b> Qwen2.5-VL writes boxes as JSON with <b>absolute pixel coordinates of the resized frame</b> (the report: it "directly uses the actual dimensions" of the input), for example <code>{"bbox_2d": [x1, y1, x2, y2], "label": "red car"}</code>. The Qwen tokenizer splits numbers into single digits, so a box of four 3-digit numbers is about 12 digit tokens plus punctuation: around 30 decode steps for one box. To draw the box on your original {{W}}×{{H}} frame, rescale by {{W}}/{{rw}} and {{H}}/{{rh}}.</p>`,
    steps: [
      ['Last vector', 'Only the final position\'s 2,048-vector after layer 36 is used.'],
      ['Read out', 'Final RMSNorm, then compare with all 151,936 rows of the (tied) table.'],
      ['Pick', 'Softmax over logits; greedy or sampled choice.'],
      ['Loop', 'Append the token, run it through 36 layers, add one KV column, repeat.'],
      ['Digits', 'A box is written digit by digit, in resized-frame pixels.']
    ],
    math: [
      { name: 'Tied output head', tex: String.raw`z=E\,\operatorname{RMSNorm}\big(h^{(36)}_{N}\big)\in\mathbb{R}^{151936}`,
        where: [['E', 'the embedding table (151,936 × 2,048), shared with the input'], ['h^{(36)}_N', 'last position after the last layer']], example: () => String.raw`2048\times151936=311{,}164{,}928\text{ shared parameters}` },
      { name: 'Softmax with temperature', tex: String.raw`p_i=\frac{e^{z_i/\tau}}{\sum_{j}e^{z_j/\tau}}`,
        where: [['z_i', 'logit of token i'], ['\\tau', 'temperature (τ → 0 is greedy)']], example: () => String.raw`z=(4.1,\,3.2,\,1.0)\;\Rightarrow\;p\approx(0.69,\,0.28,\,0.03)\quad\text{(illustrative)}` },
      { name: 'Back to original pixels', tex: String.raw`x_{\text{orig}}=x\cdot\frac{W}{\hat W},\qquad y_{\text{orig}}=y\cdot\frac{H}{\hat H}`,
        where: [['x, y', 'coordinates the model wrote (resized frame)'], ['W, H', 'original size'], ['\\hat W, \\hat H', 'resized size']],
        example: p => String.raw`\frac{${p.width}}{${p.rw}}=${(p.width / p.rw).toFixed(4)},\quad \frac{${p.height}}{${p.rh}}=${(p.height / p.rh).toFixed(4)}` }
    ],
    tags: ['FROM REPORT §2.1.2 (absolute coordinates)', 'FROM CONFIG (tie_word_embeddings)', 'STANDARD (digit tokens in Qwen tokenizer)', 'ILLUSTRATIVE logits'],
    say: 'After the last layer, the final position\'s vector is compared with every row of the same embedding table used at the input. The best token is written, appended, run through all thirty-six layers again, and added to the cache. Boxes are just text: absolute pixel numbers of the resized frame, one digit per token.'
  },
  /* ---------------------------------------------------------------- 11 */
  {
    id: 'tasks', num: '11', part: 'D', title: 'Four tasks, traced end to end',
    take: 'Same machine, different read-outs: a caption reads everything, a box leans on h and w, a "when" leans on t, and tracking must link the same object across slices that the vision encoder never connected.',
    body: `
<p>Pick a task above. For each one, the figure shows the prompt, a plausible answer, and where the answer has to get its evidence (the heat on the slices). <b>The answers and heat maps are illustrative</b>: they show the mechanism, not measured attention. The real-tensors page measures it on your own clip.</p>
<p><b>Caption.</b> Every answer token can attend to all {{vtok}} video tokens; no single position is special. <b>Box.</b> The answer is digits in resized-frame pixels, so the tokens covering the car, and their h and w positions, are what the digits must read. <b>When.</b> "When does the red car stop?" can only be answered in seconds because t positions are tied to real time; the model reads the gaps between t values. <b>Track.</b> This is your task. The Qwen2.5-VL report does not list multi-object tracking among its trained tasks; STORM-style fine-tuning teaches the format.</p>
<p>Tracking is the hard one, mechanically. The vision encoder processed each slice alone, so nothing on the vision side says that the red car in slice 2 is the red car in slice 7. The decoder has two ways to connect them: attention from later video tokens to earlier ones (similar keys across slices), and the <b>text it has already written</b>: "ID 1" and its box for earlier frames are tokens in the cache too. Which of these actually carries identity is exactly the open question of chapter 13.</p>`,
    steps: [
      ['Caption', 'Answer tokens read broadly across all slices.'],
      ['Box', 'Digits must read the car\'s tokens and their h, w positions.'],
      ['When', 'Seconds come from the gaps between t positions.'],
      ['Track', 'Identity must be linked across slices inside the decoder.']
    ],
    math: [
      { name: 'From a temporal position back to seconds', tex: String.raw`\text{seconds}=\frac{t-s_0}{2}`,
        where: [['t', 'temporal MRoPE position of a video token'], ['s_0', 'the video block\'s start offset'], ['2', 'tokens_per_second']],
        example: p => String.raw`t=s_0+${p.tPos[Math.min(3, p.tPos.length - 1)]}\;\Rightarrow\;${(p.tPos[Math.min(3, p.tPos.length - 1)] / 2).toFixed(1)}\text{ s}` }
    ],
    tags: ['FROM REPORT §2.1.2, §2.2.1 (grounding formats)', 'ILLUSTRATIVE answers and attention', 'NOT FIXED YET (how identity is carried)'],
    say: 'The same machine serves four tasks. A caption reads everything, a box leans on height and width positions, a when-question leans on time positions, and tracking has to link the same object across slices that the vision encoder never connected.'
  },
  /* ---------------------------------------------------------------- 12 */
  {
    id: 'qwen3', num: '12', part: 'E', title: 'What changes in Qwen3-VL-4B, your FYP model',
    take: 'Bigger 16 px patches, a SigLIP2 encoder, DeepStack injections into the first three layers, interleaved MRoPE, text timestamps instead of time-locked positions, and 4× more cache per token.',
    body: `
<p>Same three-part plan (encoder, merger, decoder), five real changes:</p>
<p><b>1. Bigger patches.</b> Qwen3-VL uses 16×16-pixel patches, so one token covers <b>32×32 px</b> × 2 frames. The encoder is SigLIP2-Large (about 300M parameters for the 2B and 4B models): 24 layers, width 1,024.</p>
<p><b>2. DeepStack.</b> Features from vision layers 5, 11 and 17 go through their own mergers and are <b>added</b> to the video positions of the decoder's hidden states after layers 0, 1 and 2. No extra tokens, more visual detail early.</p>
<p><b>3. Interleaved MRoPE.</b> Instead of dials 0–15 for time, the three axes take turns: dial 0 → t, 1 → h, 2 → w, 3 → t, and so on (the last four dials go to t), so each axis gets fast and slow dials: 24 t, 20 h, 20 w. The report says the chunked layout had an "imbalanced frequency spectrum".</p>
<p><b>4. Text timestamps.</b> Time is no longer in the positions. Each slice is preceded by a text timestamp such as <code>&lt;3.0 seconds&gt;</code> and its own vision_start/end. Each slice is then positioned like a separate image: t is constant inside a slice, and slices are ordered only by where they sit in the sequence. The report: time-locked positions became "excessively large and sparse" for long videos.</p>
<p><b>5. Bigger cache.</b> 36 layers, 32 query heads but <b>8</b> KV heads (2.5-VL has 2): 147,456 bytes = <b>144 KiB per token</b>, 4× more. The table compares your current clip under both models.</p>`,
    steps: [
      ['Patches', '16 px patches → 32×32 px tokens; SigLIP2-Large encoder.'],
      ['DeepStack', 'Vision layers 5, 11, 17 → separate mergers → added after decoder layers 0, 1, 2.'],
      ['Interleaved', 'Axes take turns across the 64 dials instead of three blocks.'],
      ['Timestamps', '"<3.0 seconds>" text before each slice replaces time-locked positions.'],
      ['Cache', '8 KV heads: 144 KiB per token, 4× Qwen2.5-VL-3B.']
    ],
    math: [
      { name: 'Interleaved MRoPE axis of dial j', tex: String.raw`\operatorname{axis}(j)=\begin{cases}h & j\bmod 3=1,\;j<60\\ w & j\bmod 3=2,\;j<60\\ t & \text{otherwise}\end{cases}`,
        where: [['j', 'dial index 0…63'], ['60', '3 × 20 (h and w each get 20 dials)']], example: () => String.raw`t:\,24\quad h:\,20\quad w:\,20` },
      { name: 'KV cache per token, both models', tex: String.raw`\frac{2\cdot36\cdot8\cdot128\cdot2}{2\cdot36\cdot2\cdot128\cdot2}=\frac{147{,}456}{36{,}864}=4`,
        where: [['8 vs 2', 'KV heads in Qwen3-VL-4B vs Qwen2.5-VL-3B']], example: p => String.raw`\text{your clip: }${(p.kvBytes / 2 ** 20).toFixed(1)}\text{ MiB (2.5-VL-3B)}` }
    ],
    tags: ['FROM REPORT arXiv 2511.21631 §2–2.3', 'FROM CONFIG Qwen3-VL-4B', 'FROM CODE transformers 5.24.1 (qwen3_vl)', 'COMPUTED; timestamp token counts ≈'],
    say: 'Qwen3-VL keeps the same plan with five changes: sixteen-pixel patches, DeepStack injections into the first three decoder layers, interleaved position dials, text timestamps before each slice, and eight key-value heads, which makes the cache four times bigger per token.'
  },
  /* ---------------------------------------------------------------- 13 */
  {
    id: 'identity', num: '13', part: 'E', title: 'Where could "track 1" physically live?',
    take: 'There is no identity slot in the architecture. If identity exists, it has to be spread over cached keys and values, written ID tokens, and the attention links between them. That is your research question.',
    body: `
<p>Now we can say precisely what "the identity of a tracklet" could mean inside this model. Nothing in the architecture is an object slot: there are only positions, layers and vectors. So identity, if it exists, must be <b>a pattern</b> in one or more of these places:</p>
<p><b>A. The car's own tokens.</b> In each slice the red car covers a handful of video tokens. At every layer, their keys and values are in the cache. Their mid-layer vectors may encode "red, car-shaped, here".</p>
<p><b>B. The written identity.</b> Once the model writes <code>ID 1 [x1,y1,x2,y2]</code>, those text tokens have keys and values too. Later frames can find "ID 1" by attention, which acts like a written, explicit memory.</p>
<p><b>C. The links.</b> Identity across time can only be built by attention from later positions to earlier ones (chapter 8). The pattern "ID 1 in slice 7 attends to the car tokens in slice 2" would be identity made visible.</p>
<p><b>D. A direction.</b> Interpretability work finds linear "binding" directions in language models. Whether an ID is a direction in Qwen's mid-layer space is testable with a linear probe.</p>
<p>All four are <b>NOT FIXED YET</b>: they are hypotheses to test, not facts. The real-tensors notebook already records (A) and (C): per-layer attention from each generated token to every video slice. This is the bridge to the literature phase.</p>`,
    steps: [
      ['A · Tokens', 'The car covers a few tokens per slice; their K/V sit in every layer\'s cache.'],
      ['B · Written', '"ID 1" and its box are tokens too, cached and attendable.'],
      ['C · Links', 'Cross-slice attention is the only way to connect slices.'],
      ['D · Direction', 'Maybe identity is a linear direction in middle layers: probe it.']
    ],
    math: [
      { name: 'Linear identity probe (an experiment, not a fact)', tex: String.raw`\hat y_i=\operatorname{softmax}\!\big(W\,h^{(\ell)}_i+b\big),\qquad y_i\in\{1,\dots,K\}`,
        where: [['h_i^{(\\ell)}', 'vector of a token covering an object, at layer ℓ'], ['y_i', 'the object\'s ground-truth track id'], ['W, b', 'a small trained linear map']], example: () => String.raw`\text{probe accuracy vs. }\ell\text{ would show where identity is most linear}` },
      { name: 'Cross-slice attention mass (what the notebook measures)', tex: String.raw`A^{(\ell)}_{s}=\frac{1}{H}\sum_{h=1}^{H}\sum_{j\in\text{slice }s}\alpha^{(\ell,h)}_{t j}`,
        where: [['t', 'a generated token, e.g. the "1" of "ID 1"'], ['\\alpha^{(\\ell,h)}_{tj}', 'its attention weight on position j at layer ℓ, head h'], ['H', '16 heads']], example: () => String.raw`\text{a peak on the car's tokens in old slices = identity read from the past}` }
    ],
    tags: ['NOT FIXED YET', 'STANDARD (attention, probes)', 'ILLUSTRATIVE scene'],
    say: 'There is no identity slot in this architecture. If identity exists, it is a pattern spread over the cached keys and values of the object\'s tokens, the written ID tokens, and the attention links between them. Finding out which is the research question.'
  }
  ];

  function fmt(n) { return Math.round(n).toLocaleString('en-US'); }
  root.LAB = { PARTS, MODS };
})(typeof window !== 'undefined' ? window : globalThis);
