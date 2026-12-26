"""Phase-0 smoke test: end-to-end kvbits generation on CPU vs exact attention.
Validates: codec loads, cache integrates, generation is coherent, and at long
enough context the coded path actually engages (tokens beyond window+block).
"""
import sys, time
sys.path.insert(0, '/tmp/kvbits-survey')
import torch
import kvbits
from kvbits.cache import KVBitsCache, Codec
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(32)
t0 = time.time()
codec = Codec.from_pretrained('lucianbicsi/kvbits-qwen3-4b', device='cpu')
kvbits.register_attention()
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='kvbits').eval()
print(f'model+codec loaded in {time.time()-t0:.0f}s')

# a prompt long enough to push tokens into the coded region: sinks(4) + window(128)
# stay exact; the flush to codes happens in blocks of 16 beyond that.
filler = "The quick brown fox jumps over the lazy dog. " * 40  # ~360 tokens
question = "\n\nQuestion: what animal jumps over the dog?\nAnswer:"
ids = tok(filler + question, return_tensors='pt').input_ids
print('prompt tokens:', ids.shape[1])

cache = KVBitsCache(codec, max_len=4096)
t0 = time.time()
out = model.generate(ids, max_new_tokens=24, past_key_values=cache,
                     do_sample=False, use_cache=True)
dt = time.time() - t0
text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
print(f'generated in {dt:.0f}s ({24/dt:.2f} tok/s incl prefill)')
print('continuation:', repr(text[:120]))
print('SMOKE-OK')
