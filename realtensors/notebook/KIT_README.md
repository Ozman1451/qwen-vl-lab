# Qwen2.5-VL real-tensors kit

1. `pip install -U "transformers>=4.57" accelerate "qwen-vl-utils[decord]>=0.0.14" pillow numpy`
2. Open `qwen25vl_real_tensors.ipynb`, run all cells with `VIDEO_PATH = None` (a drawn test clip).
3. Set `VIDEO_PATH` and `PROMPT` to your own clip and referring expression; run again.
4. Load the written `trace.json` in the "Qwen2.5-VL real tensors" page.

`qwen25vl_tracer.py` is the same tracer the notebook embeds, if you prefer importing it in your own scripts.
Tested end to end with transformers 5.24.1 and torch 2.15 on a tiny random Qwen2.5-VL.
