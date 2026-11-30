"""Execute the notebook's own cells (except model download) against the tiny model from test_tiny."""
import json, os, sys, nbformat
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_tiny as TT   # builds tiny model + processor (and runs its own checks)
nb = nbformat.read(os.path.join(HERE, "..", "notebook", "qwen25vl_real_tensors.ipynb"), as_version=4)
code = [c.source for c in nb.cells if c.cell_type == "code"]
g = {}
exec(code[1], g)                       # tracer module
g["register_attention"]()              # as the load cell does (binds the attention wrapper to this namespace)
exec(code[2], g)                       # settings
g["OUT_PATH"] = os.path.join(HERE, "nb_trace.json")
g["model"], g["processor"] = TT.model_lab, TT.proc   # stands in for the download cell
g["torch"] = TT.torch
exec(code[4], g)                       # video + inputs
exec(code[5], g)                       # trace + save
t = json.load(open(g["OUT_PATH"]))
print("notebook cells OK:", t["video"]["grid_thw"], len(t["attn"]["steps"]), "steps,", len(t["video"]["frames"]), "frames")
