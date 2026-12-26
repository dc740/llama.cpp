import sys
sys.path.insert(0, '/home/dc/src/llama.cpp/tools/kvbits')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_codec import capture_hidden, qwen3_kv_from_hidden

torch.set_num_threads(32)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='eager').eval()
ids = tok('The quick brown fox jumps over the lazy dog. ' * 6, return_tensors='pt').input_ids
T = ids.shape[1]
print('T =', T, flush=True)
pos = torch.arange(T)

# ground truth: model's own cache keys/values post-rope
with torch.no_grad():
    out = model(ids, use_cache=True)
kv = out.past_key_values
# recompute through our integration layer
xs, ht = capture_hidden(model, ids[0], pos)
l = 0
k_ours, v_ours = qwen3_kv_from_hidden(model, l, xs[l], pos)
# cache layout: layers[l].keys [B, H_kv, T, d]
k_ref = kv.layers[l].keys[0].transpose(0, 1)   # [T, H_kv, d]
v_ref = kv.layers[l].values[0].transpose(0, 1)
dk = (k_ours.float() - k_ref.float()).abs().max().item()
dv = (v_ours.float() - v_ref.float()).abs().max().item()
print(f'layer0 k maxdiff {dk:.4e}  v maxdiff {dv:.4e}')
print('INTEGRATION-' + ('OK' if dk < 1e-2 and dv < 1e-2 else 'FAIL'))
