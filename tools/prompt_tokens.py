"""Exact Qwen2.5-VL prompt tokenization for the lab's example question.
Tokenizer: llama.cpp models/ggml-vocab-qwen2.gguf (validated 46/46 against llama.cpp's own test file).
Special ids come from the released Qwen2.5-VL config (they are added tokens, one id each)."""
import json, sys, warnings
warnings.filterwarnings('ignore')
from transformers import AutoTokenizer
d = sys.argv[1]
tok = AutoTokenizer.from_pretrained(d, gguf_file='ggml-vocab-qwen2.gguf')
SPECIAL = {'<|im_start|>': 151644, '<|im_end|>': 151645, '<|vision_start|>': 151652, '<|vision_end|>': 151653, '<|video_pad|>': 151656}
Q = 'Track the red car: give its ID and box in every frame.'
pieces = ['<|im_start|>', 'system\nYou are a helpful assistant.', '<|im_end|>', '\n', '<|im_start|>', 'user\n',
          '<|vision_start|>', '<|video_pad|>', '<|vision_end|>', Q, '<|im_end|>', '\n', '<|im_start|>', 'assistant\n']
rows = []
for p in pieces:
    if p in SPECIAL:
        rows.append({'id': SPECIAL[p], 'text': p, 'special': True})
    else:
        for i in tok.encode(p, add_special_tokens=False):
            rows.append({'id': i, 'text': tok.decode([i]), 'special': False})
vs = next(i for i, r in enumerate(rows) if r['text'] == '<|vision_start|>')
before = vs
after = len(rows) - vs - 3
out = {'question': Q, 'tokens': rows, 'before_vision_start': before, 'after_vision_end': after,
       'text_total_incl_specials': len(rows) - 1, 'check_hello': tok.encode('Hello, world!', add_special_tokens=False)}
print(json.dumps(out, ensure_ascii=False, indent=1))
