"""End-to-end test of the tracer on a TINY random Qwen2.5-VL (same classes, tiny sizes), with a locally built
processor (real Qwen2VL image/video processors + a toy word-level tokenizer) and a synthetic video passed through
the real qwen_vl_utils.process_vision_info.  Writes realtensors/test/test_trace.json.

Checks: the trace is complete, positions match the official MRoPE rule, KV bytes match the formula,
attention rows sum to 1, and the custom attention leaves the model's outputs unchanged."""
import json, math, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "notebook"))
import qwen25vl_tracer as T

from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import (PreTrainedTokenizerFast, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
                          Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor)
from qwen_vl_utils import process_vision_info

torch.manual_seed(0)
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"]
WORDS = "system user assistant You are a helpful assistant . Track the red car : give its ID and box in every frame Frame [ ] , 0 1 2 3 4 5 6 7 8 9 \n".split(" ")
vocab = {"[UNK]": 0}
for w in WORDS + ["\n"]:
    vocab.setdefault(w, len(vocab))
for s in SPECIALS:
    vocab[s] = len(vocab)
tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit()])
tk.decoder = decoders.WordPiece(prefix="##")
tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="<|im_end|>", pad_token="<|endoftext|>",
                              additional_special_tokens=SPECIALS[1:])
tok.add_special_tokens({"additional_special_tokens": SPECIALS[1:]})
CHAT = ("{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|> system \n You are a helpful assistant . <|im_end|> \n {% endif %}"
        "<|im_start|> {{ message['role'] }} \n {% for c in message['content'] %}{% if c['type'] == 'video' %}<|vision_start|><|video_pad|><|vision_end|>{% elif c['type'] == 'text' %} {{ c['text'] }} {% endif %}{% endfor %} <|im_end|> \n {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant \n {% endif %}")
ip = Qwen2VLImageProcessor(min_pixels=3136, max_pixels=12845056)
vp = Qwen2VLVideoProcessor()
proc = Qwen2_5_VLProcessor(image_processor=ip, tokenizer=tok, video_processor=vp, chat_template=CHAT)

ids = {s: tok.convert_tokens_to_ids(s) for s in SPECIALS}
cfg = Qwen2_5_VLConfig(
    text_config=dict(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, max_position_embeddings=4096,
                     rope_parameters={"rope_type": "default", "rope_theta": 1e6, "mrope_section": [2, 3, 3]}),
    vision_config=dict(depth=4, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=64, patch_size=14,
                       spatial_merge_size=2, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[1, 3], tokens_per_second=2),
    image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
    vision_end_token_id=ids["<|vision_end|>"], bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"])

T.register_attention()
model_lab = Qwen2_5_VLForConditionalGeneration(cfg)._apply(lambda t: t).eval()
sd = model_lab.state_dict()
cfg_ref = Qwen2_5_VLConfig.from_dict(cfg.to_dict())
model_ref = Qwen2_5_VLForConditionalGeneration(cfg_ref).eval(); model_ref.load_state_dict(sd)
for m, impl in ((model_lab, T.LAB_ATTN), (model_ref, "sdpa")):
    m.set_attn_implementation(impl)
print('attn impl lab:', model_lab.config._attn_implementation, model_lab.config.text_config._attn_implementation)

# synthetic 4-second clip, 640x360, 30 fps -> frames as PIL images
def frame(t):
    im = Image.new("RGB", (640, 360), (191, 211, 222)); d = ImageDraw.Draw(im)
    d.rectangle([0, 182, 640, 300], fill=(92, 96, 102))
    x = 20 + 60 * t; d.rectangle([x, 238, x + 124, 288], fill=(198, 47, 37))
    x2 = 500 - 50 * t; d.rectangle([x2, 190, x2 + 118, 236], fill=(47, 93, 168))
    return im
NF = int(os.environ.get('FRAMES', '8'))
src = [frame(i / 30) for i in range(15 * NF)]
sampled = src[::15]   # NF frames = 2 fps
messages = [{"role": "user", "content": [{"type": "video", "video": sampled, "sample_fps": 2.0, "raw_fps": 30},
                                         {"type": "text", "text": "Track the red car : give its ID and box in every frame ."}]}]
text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
images, videos, vkw = process_vision_info(messages, return_video_kwargs=True, return_video_metadata=True)
videos, metas = zip(*videos)
videos, metas = list(videos), list(metas)
inputs = proc(text=[text], videos=videos, video_metadata=metas, return_tensors="pt", do_resize=False, **vkw)
print('inputs:', {k: tuple(v.shape) if torch.is_tensor(v) else v for k, v in inputs.items()})
sp = float(inputs["second_per_grid_ts"][0]) if torch.is_tensor(inputs["second_per_grid_ts"]) else float(inputs["second_per_grid_ts"][0])
assert abs(sp - 1.0) < 1e-6, f"second_per_grid_ts {sp} != 1.0 for 2 fps"

frames = T.frames_for_trace(videos[0])
tracer = T.Tracer(model_lab, proc, sim_dim=16)
tr = tracer.run(dict(inputs), max_new_tokens=6, frames=frames,
                meta={"source": "synthetic test clip", "src_fps": 30, "nframes": int(videos[0].shape[0]), "sample_fps": 2.0,
                      "resized": [int(videos[0].shape[2]), int(videos[0].shape[3])]})

# ---- checks
L = cfg.text_config.num_hidden_layers
assert tr["attn"]["layers"] == L and len(tr["attn"]["steps"]) == 6, (tr["attn"]["layers"], len(tr["attn"]["steps"]))
for st in tr["attn"]["steps"]:
    for li in range(L):
        tot = sum(st["slice_mass"][li]) + sum(st["other_mass"][li])
        assert abs(tot - 1.0) < 1e-3, f"attention mass {tot}"
pos = tr["positions"]; assert pos is not None
v0, nv = tr["video"]["video_start"], tr["video"]["video_tokens"]
gt, gh, gw = tr["video"]["grid_thw"]
lh, lw = gh // 2, gw // 2
# official MRoPE: t = floor(k * 2 * second_per_grid) + start ; h = row + start ; w = col + start
start = v0
for j in range(nv):
    k, r, c = j // (lh * lw), (j % (lh * lw)) // lw, j % lw
    assert pos["t"][v0 + j] == math.floor(k * sp * 2) + start, ("t", j, pos["t"][v0 + j])
    assert pos["h"][v0 + j] == r + start and pos["w"][v0 + j] == c + start, ("hw", j)
after = pos["t"][v0 + nv]
official = max(math.floor((gt - 1) * sp * 2), lh - 1, lw - 1) + start + 1
print("text position after video:", after, "official rule:", official, "tf5.24 rule:", start + max(gh, gw) // 2)
kv_expected = 2 * L * cfg.text_config.num_key_value_heads * (cfg.text_config.hidden_size // cfg.text_config.num_attention_heads) * 4 * tr["kv"]["tokens"]
assert tr["kv"]["bytes"] == kv_expected, (tr["kv"]["bytes"], kv_expected)
assert len(tr["logit_lens"]) == L and len(tr["norms"]["video"]) == L
assert len(tr["sim"]["layers"]) >= 2 and len(tr["video"]["frames"]) == min(gt, 64)
# the custom attention must not change the model's computation
with torch.no_grad():
    a = model_lab(**{k: v for k, v in inputs.items()}).logits
    b = model_ref(**{k: v for k, v in inputs.items()}).logits
print("max |logits lab - logits sdpa|:", float((a - b).abs().max()))
assert torch.allclose(a, b, atol=1e-5)
print("shapes:", [(s["name"], s["shape"]) for s in tr["shapes"]])
print("answer:", repr(tr["answer"]), "| kv:", tr["kv"], "| timing:", {k: round(v, 4) if isinstance(v, float) else v for k, v in tr["timing"].items()})
json.dump(tr, open(os.path.join(HERE, os.environ.get("OUT", "test_trace.json")), "w"))
print("OK test_trace.json", os.path.getsize(os.path.join(HERE, "test_trace.json")), "bytes")
