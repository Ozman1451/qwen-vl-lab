# qwen-vl-lab

Live pages: [Qwen2.5-VL model lab](https://claude.ai/artifact/8mKwTzQg3ztbzzFaPBJpYn) · [Qwen2.5-VL real tensors](https://claude.ai/artifact/6xeW5ybx5cSFYgvjGAXvkd) · [Qwen2.5-VL in 3D](https://claude.ai/artifact/VJsGvtUG8ueBaEFPcgfy7N) · [Where does a track's identity live?](https://claude.ai/artifact/36G1tbgYNJQSXgtv4upjwG)

An interactive lab for understanding **Qwen2.5-VL-3B** from first principles (and how **Qwen3-VL-4B** differs):
how a video is sampled, cut into patches, encoded, merged, positioned with MRoPE, read by 36 decoder layers,
and kept in the KV cache. Built for intuition first, with a math switch.

## What is here

| Path | What it is |
| --- | --- |
| `lab/` | The lab page: 13 chapters in 5 parts (A video in, B decoder, C memory, D answers, E bridges). Live figures driven by your video settings, steppers, math switch (KaTeX), Ask (Claude), read-aloud, dictation, saved questions. |
| `lab/src/engine.js` | The token / position / KV arithmetic. Mirrors qwen-vl-utils 0.0.14 and the official MRoPE rule exactly; `lab/test/engine.test.js` checks it against numbers produced by the real `qwen_vl_utils` code (`tools/reference_numbers.py`). |
| `realtensors/notebook/qwen25vl_real_tensors.ipynb` | Runs your clip through the real model on your GPU and writes `trace.json`: every tensor shape, the real token layout and positions, the measured KV cache, per-layer attention of every generated token over the video slices, logit lens, norms, a similarity map. |
| `realtensors/notebook/qwen25vl_tracer.py` | The tracer the notebook embeds (forward hooks + an SDPA wrapper that copies the last attention row; logits are unchanged). |
| `realtensors/viewer/` | The separate real-tensors page that reads `trace.json`. |
| `realtensors/test/` | End-to-end tests on a tiny random Qwen2.5-VL (same classes, tiny sizes) with the real processors and qwen-vl-utils. |
| `lab3d/` | The 3D model: the whole route in one line (frames → sampler → patch embed → 32 vision blocks → merger → splice → MRoPE → 36 decoder layers + KV shelves → output), tap any block, cut-away views of every block type, data-flow switch. Three.js r128, no build step. Full screen with **F**. |
| `lab3d/js/deck.js` | The zoom deck above the line: a drawn street clip run through the real preprocessing (frame sampling, smart_resize, antialiased bicubic with a = −0.5, CLIP normalisation, patchify order), one 2×2 block as its real 4 × 1,176 numbers (unroll animation), patch embedding, 24 windows + 2D RoPE dials, window reorder, merger order, the exact prompt token ids, the embedding table, the spliced 3,025-token sequence, the MRoPE position lattice, and the decoder's who-sees-whom mask. |
| `lab3d/js/enrich.js` | Space / time / vision–text tags for every stage, named formulas (KaTeX) in every card, and the compression ledger. |
| `identity/` | Research page: seven places a track's identity could live inside Qwen2.5-VL, tests to find out (probes, tracking heads, swaps, KV transplant), read-outs, and ways to train the model to output identity and feed it back after occlusion or a KV reset. Sources checked; notes in `identity/notes.md`. |
| `tools/prompt_tokens.py` | Exact Qwen2 tokenization of the example prompt (llama.cpp `ggml-vocab-qwen2.gguf`, validated 46/46). |
| `facts/qwen_vl_facts.json` | Every architecture number with its source (report, config, code). |

## Sources

* Qwen2.5-VL Technical Report, arXiv 2502.13923 (architecture, window attention, absolute-time MRoPE, coordinates).
* `Qwen/Qwen2.5-VL-3B-Instruct` config.json (layer sizes, token ids). Where the report's Table 1 differs from the
  released config (LLM intermediate 4,864 vs 11,008; ViT 3,456 vs 3,420; vocab 151,646 vs 151,936) the config wins.
* qwen-vl-utils 0.0.14, transformers 5.24.1 (`qwen2_5_vl`, `qwen3_vl`), QwenLM `qwen-vl-finetune/qwenvl/data/rope2d.py`.
* Qwen3-VL Technical Report, arXiv 2511.21631, and the Qwen3-VL-4B-Instruct config.

## A finding worth knowing

In transformers 5.24.1, `Qwen2_5_VLModel.get_rope_index` advances the position after a video by `max(h, w) / 2` only.
The official Qwen training code (and transformers 4.57) uses `max(t, h, w) + 1`. For long videos these differ: in our
tiny-model run with 24 slices the first text token after the video got position 34 instead of 59. The notebook prints
which rule your installed version uses.

## Run

```bash
# lab engine tests
python3 tools/reference_numbers.py > lab/test/reference.json && node lab/test/engine.test.js
# build the lab page (needs: npm install in lab/)
cd lab && npm install && node build.js <real-tensors-page-url>
# notebook end-to-end test on a tiny random model (CPU)
python3 realtensors/test/test_tiny.py && python3 realtensors/test/run_notebook_cells.py
```

On your GPU: open `realtensors/notebook/qwen25vl_real_tensors.ipynb`, run it with `VIDEO_PATH = None` first, then with your clip.
