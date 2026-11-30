"""Real-tensor tracer for Qwen2.5-VL (3B by default).

Runs one video + prompt through the real model with forward hooks and a thin attention wrapper, and writes a
compact trace.json for the "Qwen2.5-VL real tensors" viewer page:
  - every tensor shape along the route (pixels -> patches -> vision blocks -> merger -> decoder -> logits -> KV)
  - the exact token layout and the MRoPE (t, h, w) positions the model actually used
  - KV cache size measured from the cache object, timings and GPU memory
  - per-layer attention of every generated token: mass on each video slice, plus per-token maps on some layers
  - logit lens at the last prompt position (top-5 per layer)
  - hidden-state norms per layer (text vs video tokens)
  - 64-dim random projections of video-token hidden states at a few layers, for the similarity explorer

Nothing here changes the model's computation: the attention wrapper calls the normal SDPA kernel and only
re-computes the last query row's softmax on the side.
Tested with transformers 5.24.1 / torch 2.15 (a tiny random Qwen2.5-VL); written to also run on 4.5x.
"""
import base64, io, json, math, time, platform
import numpy as np
import torch

LAB_ATTN = "lab_sdpa"


class _Cap:
    active = False
    rows = []          # list of (layer_idx, cpu float tensor [K]) for the last query row, head-averaged
    n_layers = None


CAP = _Cap()


def register_attention():
    """Register an attention function that is plain SDPA plus a side copy of the last query row's weights."""
    from transformers import AttentionInterface
    try:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
    except ImportError:  # very old versions
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        sdpa_attention_forward = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def lab_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        out = sdpa_attention_forward(module, query, key, value, attention_mask, *args, **kwargs)
        li = getattr(module, "layer_idx", None)
        if CAP.active and li is not None and query.dim() == 4 and key.dim() == 4:
            with torch.no_grad():
                q = query[:, :, -1:, :].float()                      # [B, H, 1, D]
                n_rep = q.shape[1] // key.shape[1]
                k = key.float().repeat_interleave(n_rep, dim=1)      # [B, H, K, D]  (head h uses kv head h // n_rep)
                scale = kwargs.get("scaling") or getattr(module, "scaling", None) or q.shape[-1] ** -0.5
                w = torch.matmul(q, k.transpose(-1, -2)) * scale     # last row of a causal mask sees every key
                w = torch.softmax(w, dim=-1)[0, :, 0, :]             # [H, K]
                CAP.rows.append((int(li), w.mean(0).cpu()))
        return out

    AttentionInterface.register(LAB_ATTN, lab_sdpa)
    return LAB_ATTN


# ----------------------------------------------------------------------------------------------- helpers
def _named(model, last):
    for name, mod in model.named_modules():
        if name.split(".")[-1] == last:
            return name, mod
    return None, None


def find_parts(model):
    _, visual = _named(model, "visual")
    text = None
    for name, mod in model.named_modules():
        if hasattr(mod, "layers") and hasattr(mod, "embed_tokens") and hasattr(mod, "norm"):
            text = mod
            break
    lm_head = model.get_output_embeddings()
    return visual, text, lm_head


def kv_tensors(cache):
    """Yield (keys, values) per layer for DynamicCache (4.5x/5.x) or legacy tuples."""
    if cache is None:
        return []
    if hasattr(cache, "layers"):
        out = []
        for lay in cache.layers:
            k = getattr(lay, "keys", None)
            v = getattr(lay, "values", None)
            if k is not None:
                out.append((k, v))
        if out:
            return out
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    if isinstance(cache, (tuple, list)):
        return [(kv[0], kv[1]) for kv in cache]
    return []


def b64_u8(arr):
    return base64.b64encode(np.asarray(arr, dtype=np.uint8).tobytes()).decode()


def b64_i8(arr):
    return base64.b64encode(np.asarray(arr, dtype=np.int8).tobytes()).decode()


def frame_data_uri(frame_chw, width=320):
    from PIL import Image
    a = frame_chw
    if torch.is_tensor(a):
        a = a.detach().float().cpu().numpy()
    a = np.clip(a, 0, 255).astype(np.uint8).transpose(1, 2, 0)
    im = Image.fromarray(a)
    h = max(1, round(im.height * width / im.width))
    im = im.resize((width, h))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def segments_from_ids(ids, cfg):
    """Contiguous runs of text / special / video tokens in the prompt."""
    vid = getattr(cfg, "video_token_id", None)
    img = getattr(cfg, "image_token_id", None)
    segs, cur, start = [], None, 0
    for i, t in enumerate(ids):
        kind = "video" if t == vid else ("image" if t == img else "text")
        if kind != cur:
            if cur is not None:
                segs.append({"kind": cur, "start": start, "end": i})
            cur, start = kind, i
    segs.append({"kind": cur, "start": start, "end": len(ids)})
    return segs


# ----------------------------------------------------------------------------------------------- tracer
class Tracer:
    def __init__(self, model, processor, map_layers=None, sim_layers=None, sim_dim=64, seed=0):
        self.model, self.processor = model, processor
        self.visual, self.text, self.lm_head = find_parts(model)
        n = len(self.text.layers)
        self.n_layers = n
        self.map_layers = map_layers if map_layers is not None else sorted(set([0, n // 6, n // 3, n // 2, 2 * n // 3, 5 * n // 6, n - 1]))
        self.sim_layers = sim_layers if sim_layers is not None else sorted(set([0, n // 6, n // 3, n // 2, 2 * n // 3, 5 * n // 6, n - 1]))
        g = torch.Generator().manual_seed(seed)
        d = self.text.config.hidden_size if hasattr(self.text, "config") else model.config.hidden_size
        self.R = torch.randn(d, sim_dim, generator=g) / math.sqrt(sim_dim)
        self.shapes = []
        self.handles = []

    def _shape(self, name, t, note=""):
        if torch.is_tensor(t):
            self.shapes.append({"name": name, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "note": note})

    def _hooks(self, vid_idx, txt_idx):
        st = self.state
        V = self.visual
        if V is not None:
            pe = getattr(V, "patch_embed", None)
            if pe is not None:
                self.handles.append(pe.register_forward_hook(lambda m, a, o: (self._shape("vision patch_embed out", o, "one 1,280-vector per 2x14x14 brick"))))
            blocks = getattr(V, "blocks", [])
            for i, b in enumerate(blocks):
                def bh(m, a, o, i=i):
                    h = o[0] if isinstance(o, (tuple, list)) else o
                    st["vision_norms"].append(float(h.float().norm(dim=-1).mean()))
                    if i in (0, len(blocks) - 1):
                        self._shape(f"vision block {i} out", h, "rows are in window order inside the encoder")
                self.handles.append(b.register_forward_hook(bh))
            mg = getattr(V, "merger", None)
            if mg is not None:
                self.handles.append(mg.register_forward_hook(lambda m, a, o: self._shape("merger out (video tokens)", o, "2x2 bricks -> one LLM-width token")))
        # text model: positions + timing
        def pre(m, args, kwargs):
            if st["calls"] == 0:
                pid = kwargs.get("position_ids")
                if pid is not None:
                    st["position_ids"] = pid.detach().cpu()
                emb = kwargs.get("inputs_embeds")
                if emb is not None:
                    self._shape("decoder input (inputs_embeds)", emb, "text rows + scattered video rows")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            st["t0"] = time.perf_counter()
        def post(m, args, kwargs, out):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            st["call_times"].append(time.perf_counter() - st["t0"])
            st["calls"] += 1
        self.handles.append(self.text.register_forward_pre_hook(pre, with_kwargs=True))
        self.handles.append(self.text.register_forward_hook(post, with_kwargs=True))
        # decoder layers: norms, logit-lens vectors, similarity projections (prefill only)
        vid_t = torch.tensor(vid_idx, dtype=torch.long)
        txt_t = torch.tensor(txt_idx, dtype=torch.long)
        for li, layer in enumerate(self.text.layers):
            def lh(m, a, o, li=li):
                h = o[0] if isinstance(o, (tuple, list)) else o
                if h.dim() != 3 or h.shape[1] <= 1:
                    return
                if li == 0:
                    self._shape("decoder layer 0 out", h, "residual stream after one layer")
                hc = h[0].float()
                nv = hc[vid_t.to(hc.device)].norm(dim=-1).mean() if len(vid_idx) else torch.tensor(0.0)
                nt = hc[txt_t.to(hc.device)].norm(dim=-1).mean() if len(txt_idx) else torch.tensor(0.0)
                st["norms_video"].append(float(nv)); st["norms_text"].append(float(nt))
                st["last_vecs"].append(hc[-1].cpu())
                if li in self.sim_layers and len(vid_idx):
                    pv = (hc[vid_t.to(hc.device)] @ self.R.to(hc.device)).cpu()
                    st["sim"][li] = pv
            self.handles.append(layer.register_forward_hook(lh))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    @torch.no_grad()
    def run(self, inputs, max_new_tokens=48, frames=None, meta=None):
        model, tok = self.model, self.processor.tokenizer
        dev = next(model.parameters()).device
        inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        ids = inputs["input_ids"][0].tolist()
        cfg = model.config
        segs = segments_from_ids(ids, cfg)
        vid_idx = [i for i, t in enumerate(ids) if t == getattr(cfg, "video_token_id", -1)]
        vset = set(vid_idx)
        txt_idx = [i for i in range(len(ids)) if i not in vset]
        self.state = {"vision_norms": [], "norms_video": [], "norms_text": [], "last_vecs": [], "sim": {},
                      "position_ids": None, "calls": 0, "call_times": [], "t0": 0.0}
        for k in ("pixel_values_videos", "video_grid_thw", "input_ids", "second_per_grid_ts"):
            if k in inputs and torch.is_tensor(inputs[k]):
                self._shape(k, inputs[k], {"pixel_values_videos": "every brick unrolled: 3 x 2 x 14 x 14 = 1,176",
                                           "video_grid_thw": "(slices, brick rows, brick cols)"}.get(k, ""))
        self._hooks(vid_idx, txt_idx)
        CAP.rows = []
        CAP.active = True
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        t_start = time.perf_counter()
        try:
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 return_dict_in_generate=True, use_cache=True)
        finally:
            CAP.active = False
            self.remove()
        t_total = time.perf_counter() - t_start
        st = self.state
        seq = out.sequences[0].tolist()
        gen_ids = seq[len(ids):]
        gen_strs = [tok.decode([t]) for t in gen_ids]
        answer = tok.decode(gen_ids, skip_special_tokens=True)
        # ---- KV cache measured on the object
        kvs = kv_tensors(getattr(out, "past_key_values", None))
        kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kvs)
        kv_tokens = int(kvs[0][0].shape[-2]) if kvs else 0
        if kvs:
            self._shape("KV cache keys, one layer", kvs[0][0], "[batch, kv heads, tokens, head size], stored after MRoPE")
            self._shape("KV cache values, one layer", kvs[0][1], "")
        # ---- positions
        pos = st["position_ids"]
        positions = None
        if pos is not None:
            p = pos
            if p.dim() == 3 and p.shape[0] == 4:   # some versions prepend text positions
                p = p[1:]
            if p.dim() == 3:
                positions = {"t": p[0, 0].tolist(), "h": p[1, 0].tolist(), "w": p[2, 0].tolist()}
            elif p.dim() == 2:
                positions = {"t": p[0].tolist(), "h": p[0].tolist(), "w": p[0].tolist()}
        # ---- logit lens at the last prompt position
        lens = []
        norm = self.text.norm
        W = self.lm_head.weight
        for li, v in enumerate(st["last_vecs"][: self.n_layers]):
            z = (norm(v.to(W.device, W.dtype)[None, None, :]).float() @ W.float().T)[0, 0]
            pr = torch.softmax(z, -1)
            top = torch.topk(pr, 5)
            lens.append({"layer": li + 1, "top": [[tok.decode([int(i)]), round(float(p_), 4)] for p_, i in zip(top.values, top.indices)]})
        # ---- attention rows -> per step, per layer
        L = self.n_layers
        rows = CAP.rows
        steps = []
        grid = inputs.get("video_grid_thw")
        T = int(grid[0][0]) if grid is not None else 0
        per_slice = (len(vid_idx) // T) if T else 0
        vstart = vid_idx[0] if vid_idx else 0
        maps = {li: [] for li in self.map_layers}
        n_steps = len(rows) // L
        for s in range(n_steps):
            chunk = rows[s * L:(s + 1) * L]
            by_layer = {li: w for li, w in chunk}
            slice_mass, other = [], []
            for li in range(L):
                w = by_layer.get(li)
                if w is None:
                    slice_mass.append([0.0] * T); other.append([0, 0, 0]); continue
                vw = w[vstart: vstart + len(vid_idx)] if vid_idx else torch.zeros(0)
                sm = [float(vw[k * per_slice:(k + 1) * per_slice].sum()) for k in range(T)] if T else []
                before = float(w[:vstart].sum()) if vid_idx else float(w[:len(ids)].sum())
                after_prompt = float(w[vstart + len(vid_idx): len(ids)].sum()) if vid_idx else 0.0
                gen_part = float(w[len(ids):].sum())
                slice_mass.append([round(x, 5) for x in sm]); other.append([round(before, 5), round(after_prompt, 5), round(gen_part, 5)])
                if li in maps and len(vw):
                    mx = float(vw.max()) or 1.0
                    maps[li].append({"max": mx, "q": b64_u8(np.round(vw.numpy() / mx * 255))})
            steps.append({"token": gen_strs[s] if s < len(gen_strs) else "", "slice_mass": slice_mass, "other_mass": other})
        # ---- similarity projections (int8)
        sim = {"layers": [], "dim": int(self.R.shape[1]), "scale": [], "data": []}
        for li in sorted(st["sim"]):
            pv = st["sim"][li].numpy()
            sc = float(np.abs(pv).max()) / 127.0 or 1.0
            sim["layers"].append(li + 1); sim["scale"].append(sc); sim["data"].append(b64_i8(np.round(pv / sc)))
        # ---- text tokens (strings for every non-video prompt position)
        txt_tokens = [[i, tok.decode([ids[i]])] for i in txt_idx]
        times = st["call_times"]
        tr = {
            "version": 1,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "model": getattr(model.config, "_name_or_path", "") or "Qwen2.5-VL",
            "env": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                    "python": platform.python_version(), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "dtype": str(next(model.parameters()).dtype).replace("torch.", "")},
            "config": {"layers": L, "hidden": int(W.shape[1]), "vocab": int(W.shape[0]),
                       "kv_heads": int(kvs[0][0].shape[1]) if kvs else None, "head_dim": int(kvs[0][0].shape[-1]) if kvs else None},
            "prompt_len": len(ids), "answer": answer, "generated": gen_strs,
            "video": dict(meta or {}, grid_thw=[int(x) for x in grid[0].tolist()] if grid is not None else None,
                          second_per_grid_t=float(inputs["second_per_grid_ts"][0]) if "second_per_grid_ts" in inputs and torch.is_tensor(inputs["second_per_grid_ts"]) else (meta or {}).get("second_per_grid_t"),
                          frames=frames or [], video_start=vstart, video_tokens=len(vid_idx), tokens_per_slice=per_slice),
            "segments": segs, "text_tokens": txt_tokens, "positions": positions,
            "shapes": self.shapes,
            "kv": {"bytes": kv_bytes, "tokens": kv_tokens, "per_token": (kv_bytes / kv_tokens) if kv_tokens else None,
                   "layers": len(kvs), "key_shape": list(kvs[0][0].shape) if kvs else None, "dtype": str(kvs[0][0].dtype).replace("torch.", "") if kvs else None},
            "memory": {"before_generate": mem_before, "peak": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None},
            "timing": {"total_s": t_total, "prefill_s": times[0] if times else None,
                       "decode_s_mean": (sum(times[1:]) / max(1, len(times) - 1)) if len(times) > 1 else None, "decoder_calls": len(times)},
            "vision_norms": st["vision_norms"], "norms": {"text": st["norms_text"][:L], "video": st["norms_video"][:L]},
            "logit_lens": lens,
            "attn": {"layers": L, "slices": T, "map_layers": [li + 1 for li in self.map_layers], "steps": steps,
                     "maps": {str(li + 1): maps[li] for li in self.map_layers}},
            "sim": sim,
        }
        return tr


def frames_for_trace(video, max_frames=64, width=320):
    """First frame of every 2-frame slice, as small JPEG data URIs (video: tensor [T, C, H, W], 0..255)."""
    if video is None:
        return []
    T = video.shape[0]
    idx = list(range(0, T - 1, 2))
    if len(idx) > max_frames:
        step = len(idx) / max_frames
        idx = [idx[int(i * step)] for i in range(max_frames)]
    return [{"slice": i // 2, "uri": frame_data_uri(video[i], width)} for i in idx]
