"""Build realtensors/notebook/qwen25vl_real_tensors.ipynb from the tested tracer module (so notebook == tested code)."""
import nbformat as nbf, os
HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "realtensors", "notebook")
tracer_src = open(os.path.join(NB, "qwen25vl_tracer.py")).read()

md0 = """# Qwen2.5-VL real tensors

This notebook runs **one video + one prompt** through the real **Qwen2.5-VL-3B-Instruct** on your GPU and records what actually happens inside:
every tensor shape on the route, the exact token layout and MRoPE positions, the KV cache measured on the cache object,
per-layer attention of every generated token over the video slices, a logit lens, hidden-state norms and a
similarity map between video tokens.

It writes **`trace.json`**. Open the *Qwen2.5-VL real tensors* page and load that file to explore it.

* GPU: the 3B model in bf16 needs about 7.5 GB, so a 16 GB card fits it with a short clip (10 to 60 s at 2 fps is plenty).
* Leave `VIDEO_PATH = None` to run a drawn test clip first. Then set it to your own clip.
* Nothing changes the model's computation: the attention wrapper calls the normal SDPA kernel and only re-computes the
  last query row on the side (checked against plain SDPA: identical logits).
* Tested end to end with transformers 5.24.1 and torch 2.15 on a tiny random Qwen2.5-VL; written to also work on 4.5x."""

c_install = """# Run once (uncomment). decord is the fastest video reader for qwen-vl-utils.
# !pip install -U "transformers>=4.57" accelerate "qwen-vl-utils[decord]>=0.0.14" pillow numpy
import torch, transformers, sys
print("torch", torch.__version__, "| transformers", transformers.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")"""

c_settings = """# ---- settings ----
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
VIDEO_PATH = None            # e.g. "/home/you/clips/street.mp4"; None = drawn test clip
FPS = 2.0                    # sampling rate (the model's default is 2)
MAX_PIXELS = None            # per-frame pixel cap, e.g. 360*640; None = qwen-vl-utils default (768 tokens' worth)
PROMPT = "Track the red car: give its ID and box in every frame."
MAX_NEW_TOKENS = 48          # each generated token = one full decoder pass + one KV column
OUT_PATH = "trace.json"
"""

c_load = """register_attention()
from transformers import AutoProcessor
try:
    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVL
except ImportError:
    from transformers import AutoModelForImageTextToText as QwenVL
dtype_kw = {"dtype": torch.bfloat16}
try:
    model = QwenVL.from_pretrained(MODEL_ID, attn_implementation=LAB_ATTN, device_map="cuda", **dtype_kw).eval()
except TypeError:  # older versions call it torch_dtype
    model = QwenVL.from_pretrained(MODEL_ID, attn_implementation=LAB_ATTN, device_map="cuda", torch_dtype=torch.bfloat16).eval()
processor = AutoProcessor.from_pretrained(MODEL_ID)
print("attention:", model.config._attn_implementation)
print("weights on GPU: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))"""

c_video = """from qwen_vl_utils import process_vision_info
from PIL import Image, ImageDraw

def drawn_clip(seconds=8, fps=30, w=640, h=360):
    \"\"\"A drawn street: a red car that waits from 3 to 5 s, a blue car going left, a parked yellow van.\"\"\"
    frames = []
    for i in range(int(seconds * fps)):
        t = i / fps
        im = Image.new("RGB", (w, h), (191, 211, 222)); d = ImageDraw.Draw(im)
        d.rectangle([0, 150, w, 182], fill=(207, 202, 192)); d.rectangle([0, 182, w, 300], fill=(92, 96, 102))
        d.rectangle([0, 300, w, h], fill=(207, 202, 192))
        xr = 20 + (230 * t / 3 if t < 3 else 230 if t < 5 else 230 + 250 * (t - 5) / 5)
        d.rectangle([xr, 238, xr + 124, 288], fill=(198, 47, 37))
        xb = 500 - 48 * t; d.rectangle([xb, 190, xb + 118, 236], fill=(47, 93, 168))
        d.rectangle([430, 132, 562, 190], fill=(227, 168, 19))
        frames.append(im)
    return frames

if VIDEO_PATH:
    vid = {"type": "video", "video": VIDEO_PATH, "fps": FPS}
else:
    src = drawn_clip()
    step = int(round(30 / FPS))
    vid = {"type": "video", "video": src[::step], "sample_fps": FPS, "raw_fps": 30}
if MAX_PIXELS:
    vid["max_pixels"] = MAX_PIXELS
messages = [{"role": "user", "content": [vid, {"type": "text", "text": PROMPT}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
try:   # qwen-vl-utils >= 0.0.14: pass real frame metadata so second_per_grid_ts comes from the true sampling rate
    images, videos, vkw = process_vision_info(messages, return_video_kwargs=True, return_video_metadata=True)
    videos, metas = zip(*videos); videos, metas = list(videos), list(metas)
    inputs = processor(text=[text], videos=videos, video_metadata=metas, return_tensors="pt", do_resize=False, **vkw)
except TypeError:
    images, videos, vkw = process_vision_info(messages, return_video_kwargs=True)
    metas = None
    inputs = processor(text=[text], videos=videos, return_tensors="pt", **vkw)
v = videos[0]
meta = {"source": VIDEO_PATH or "drawn test clip", "nframes": int(v.shape[0]), "resized": [int(v.shape[2]), int(v.shape[3])],
        "requested_fps": FPS}
if metas:
    m0 = metas[0]
    meta.update({k: (float(m0[k]) if isinstance(m0.get(k), (int, float)) else None) for k in ("fps", "total_num_frames") if k in m0})
print({k: tuple(x.shape) if hasattr(x, "shape") else x for k, x in inputs.items()})
print("frames", meta["nframes"], "resized to", meta["resized"], "| second_per_grid_ts", inputs.get("second_per_grid_ts"))"""

c_run = """import json
tracer = Tracer(model, processor)
trace = tracer.run(dict(inputs), max_new_tokens=MAX_NEW_TOKENS, frames=frames_for_trace(videos[0]), meta=meta)
with open(OUT_PATH, "w") as f:
    json.dump(trace, f)
import os
print("answer:", trace["answer"])
print("prompt tokens:", trace["prompt_len"], "| video tokens:", trace["video"]["video_tokens"], "| grid_thw:", trace["video"]["grid_thw"])
print("KV cache: %.1f MiB for %d tokens (%.0f bytes/token)" % (trace["kv"]["bytes"] / 2**20, trace["kv"]["tokens"], trace["kv"]["per_token"]))
print("prefill %.2f s | decode %.1f ms/token | peak GPU %.2f GB" % (trace["timing"]["prefill_s"], 1000 * (trace["timing"]["decode_s_mean"] or 0), (trace["memory"]["peak"] or 0) / 1e9))
p = trace["positions"]; v0 = trace["video"]["video_start"]; nv = trace["video"]["video_tokens"]
print("first text position after the video:", p["t"][v0 + nv], "(official Qwen rule: max(t,h,w)+1 =", max(p["t"][v0:v0+nv] + p["h"][v0:v0+nv] + p["w"][v0:v0+nv]) + 1, ")")
print("saved", OUT_PATH, "%.1f MB" % (os.path.getsize(OUT_PATH) / 1e6))"""

md_end = """## Next
Open the **Qwen2.5-VL real tensors** page and load `trace.json` (button or drag and drop).

Things worth trying once it works:
* Your own STORM / Refer-KITTI clip with a referring prompt, then look at *Attention to slices* while the model writes each ID.
* Compare `FPS = 1, 2, 4`: watch the t positions change and the token count change.
* The *Similarity explorer*: tap the object in an early slice and see whether its tokens in later slices light up, layer by layer.
* The position line printed above: if it differs from the official rule, your transformers version is using the newer 5.x rule (see chapter 06 of the lab)."""

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(md0), nbf.v4.new_code_cell(c_install),
            nbf.v4.new_markdown_cell("## The tracer (hooks + attention wrapper)"), nbf.v4.new_code_cell(tracer_src),
            nbf.v4.new_markdown_cell("## Settings"), nbf.v4.new_code_cell(c_settings),
            nbf.v4.new_markdown_cell("## Load the model with the tracing attention"), nbf.v4.new_code_cell(c_load),
            nbf.v4.new_markdown_cell("## Video and prompt through the real preprocessing"), nbf.v4.new_code_cell(c_video),
            nbf.v4.new_markdown_cell("## Trace and save"), nbf.v4.new_code_cell(c_run),
            nbf.v4.new_markdown_cell(md_end)]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(NB, "qwen25vl_real_tensors.ipynb")
nbf.write(nb, out)
print("wrote", out)
# also emit the cells as a plain script for a syntax check
with open(os.path.join(NB, "_nb_as_script.py"), "w") as f:
    f.write("\n\n".join([tracer_src, c_settings, c_load, c_video, c_run]))
