"""Reference numbers for the lab's JS engine, computed with the REAL qwen-vl-utils code.

The pure functions (smart_resize, smart_nframes, ...) are pulled out of the installed
qwen_vl_utils/vision_process.py with `ast`, so nothing is re-typed by hand and torch is not needed.
MRoPE positions follow QwenLM's official fine-tune code (rope2d.get_rope_index_25) and, for
comparison, transformers 5.24.1's get_rope_index.

Run:  python3 tools/reference_numbers.py > lab/test/reference.json
"""
import ast, json, logging, math, sys, importlib.util, pathlib

spec = importlib.util.find_spec("qwen_vl_utils")
src_path = pathlib.Path(spec.submodule_search_locations[0]) / "vision_process.py"
tree = ast.parse(src_path.read_text())
keep_funcs = {"round_by_factor", "ceil_by_factor", "floor_by_factor", "smart_resize", "smart_nframes"}
nodes = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in keep_funcs:
        nodes.append(node)
    elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets):
        nodes.append(node)
import typing
ns = {"math": math, "logging": logging, "logger": logging.getLogger("ref"), "os": __import__("os"),
      "Optional": typing.Optional, "Tuple": typing.Tuple, "Dict": typing.Dict, "Any": typing.Any, "Union": typing.Union}
for node in nodes:  # constants that depend on video readers etc. are skipped
    try:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(src_path), "exec"), ns)
    except NameError:
        pass

smart_resize = ns["smart_resize"]
smart_nframes = ns["smart_nframes"]
SPATIAL_MERGE_SIZE = ns["SPATIAL_MERGE_SIZE"]
VIDEO_MIN_TOKEN_NUM = ns["VIDEO_MIN_TOKEN_NUM"]
VIDEO_MAX_TOKEN_NUM = ns["VIDEO_MAX_TOKEN_NUM"]
FRAME_FACTOR = ns["FRAME_FACTOR"]
MODEL_SEQ_LEN = ns["MODEL_SEQ_LEN"]

PATCH = 14
FACTOR = PATCH * SPATIAL_MERGE_SIZE  # 28
TOKENS_PER_SECOND = 2
KV_BYTES_PER_TOKEN = 2 * 36 * 2 * 128 * 2


def linspace_round(n_total, n):
    """torch.linspace(0, total-1, n).round().long()  (round half to even, like torch)."""
    if n == 1:
        return [0]
    step = (n_total - 1) / (n - 1)
    return [int(round(i * step)) for i in range(n)]


def video_case(width, height, duration_s, src_fps, fps=2.0, text_before=14, text_after=15):
    total_frames = int(round(duration_s * src_fps))
    nframes = smart_nframes({"fps": fps}, total_frames=total_frames, video_fps=src_fps)
    idx = linspace_round(total_frames, nframes)
    sample_fps = nframes / max(total_frames, 1e-6) * src_fps
    min_pixels = VIDEO_MIN_TOKEN_NUM * FACTOR * FACTOR
    total_pixels = MODEL_SEQ_LEN * FACTOR * FACTOR * 0.9
    max_pixels = max(min(VIDEO_MAX_TOKEN_NUM * FACTOR * FACTOR, total_pixels / nframes * FRAME_FACTOR), int(min_pixels * 1.05))
    rh, rw = smart_resize(height, width, factor=FACTOR, min_pixels=min_pixels, max_pixels=max_pixels)
    grid_t, grid_h, grid_w = nframes // 2, rh // PATCH, rw // PATCH
    llm_h, llm_w = grid_h // 2, grid_w // 2
    second_per_grid_t = 2 / sample_fps
    interval = second_per_grid_t * TOKENS_PER_SECOND
    t_pos = [int(k * interval) for k in range(grid_t)]  # .long() truncates toward zero
    start = text_before + 1  # positions 0..text_before-1 for text, vision_start at text_before
    # official convention: vision block positions = (t, h, w) + start; next text = max + 1
    vis_max = max(t_pos[-1], llm_h - 1, llm_w - 1) + start
    next_official = vis_max + 1
    next_tf524 = start + max(grid_h, grid_w) // 2
    n_video_tokens = grid_t * llm_h * llm_w
    seq_len = text_before + 1 + n_video_tokens + 1 + text_after
    return {
        "input": {"width": width, "height": height, "duration_s": duration_s, "src_fps": src_fps, "fps": fps},
        "total_frames": total_frames, "nframes": nframes, "frame_indices": idx, "sample_fps": sample_fps,
        "min_pixels": min_pixels, "max_pixels": max_pixels, "resized_h": rh, "resized_w": rw,
        "grid_t": grid_t, "grid_h": grid_h, "grid_w": grid_w, "patches": grid_t * grid_h * grid_w,
        "video_tokens": n_video_tokens, "tokens_per_slice": llm_h * llm_w,
        "second_per_grid_t": second_per_grid_t, "t_positions": t_pos,
        "vision_start_pos": text_before, "video_block_start": start,
        "next_text_pos_official": next_official, "next_text_pos_tf524": next_tf524,
        "seq_len": seq_len, "kv_bytes": seq_len * KV_BYTES_PER_TOKEN,
    }


def image_case(width, height, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28):
    rh, rw = smart_resize(height, width, factor=FACTOR, min_pixels=min_pixels, max_pixels=max_pixels)
    gh, gw = rh // PATCH, rw // PATCH
    return {"input": {"width": width, "height": height}, "resized_h": rh, "resized_w": rw,
            "grid_h": gh, "grid_w": gw, "tokens": (gh // 2) * (gw // 2)}


def param_counts():
    # vision (Qwen2.5-VL-3B config)
    d, inter, depth = 1280, 3420, 32
    patch_embed = d * 3 * 2 * 14 * 14
    block = 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + 2 * (d * inter + inter) + (inter * d + d)
    merger = d + (5120 * 5120 + 5120) + (5120 * 2048 + 2048)
    vit = patch_embed + depth * block + merger
    h, L, nh, nkv, hd, im, V = 2048, 36, 16, 2, 128, 11008, 151936
    attn = (h * nh * hd + nh * hd) + 2 * (h * nkv * hd + nkv * hd) + nh * hd * h
    mlp = 3 * h * im
    layer = attn + mlp + 2 * h
    llm = V * h + L * layer + h
    return {"vit_incl_merger": vit, "vit_block": block, "merger": merger, "patch_embed": patch_embed,
            "llm": llm, "llm_layer": layer, "llm_attn": attn, "llm_mlp": mlp, "embed": V * h, "total": vit + llm}


cases = [
    video_case(640, 360, 10, 30),
    video_case(1280, 720, 10, 30),
    video_case(1920, 1080, 30, 30),
    video_case(854, 480, 8, 25, fps=1.0),
    video_case(1280, 720, 60, 30, fps=4.0),
    video_case(1280, 720, 3, 30, fps=2.0),
    video_case(640, 480, 120, 24, fps=0.5),
    video_case(1920, 1080, 600, 30, fps=2.0),
    video_case(350, 350, 5, 30, fps=3.0),
    video_case(3840, 2160, 20, 60, fps=2.0),
]
images = [image_case(640, 360), image_case(1920, 1080), image_case(350, 350), image_case(4000, 3000), image_case(50, 50)]

json.dump({"videos": cases, "images": images, "params": param_counts(), "kv_bytes_per_token": KV_BYTES_PER_TOKEN},
          sys.stdout, indent=1)
