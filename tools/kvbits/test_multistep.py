import sys
sys.path.insert(0, '/home/dc/src/llama.cpp/tools/kvbits')
import torch, time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_codec import (CodecPair, Whitening, calibrate_whitening, start_band,
                         band_slices, band_indices, train_loop, wiki_tokens)

torch.set_num_threads(32)
torch.manual_seed(0)
print('loading model...', flush=True)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='eager').eval()
for p in model.parameters():
    p.requires_grad_(False)

L, H_kv, d, theta = 36, 8, 128, 1e6
wh = Whitening(L, H_kv, d, theta, 'cpu')
wiki = wiki_tokens(tok)
print('wiki', len(wiki), flush=True)

# calibrate whitening on wiki slices
cal_ids = [wiki[i*200:(i+1)*200+200] for i in range(3)]
print('calibrating...', flush=True)
calibrate_whitening(model, wh, cal_ids, 'cpu')

# real init at reduced scale: 2 chunks x 1024 tokens at spread positions
chunk = 1024
ids_chunks = [wiki[:chunk], wiki[chunk:2*chunk]]
pos_chunks = [torch.arange(chunk), torch.arange(chunk) + 2048]
print('start_band init...', flush=True)
E_list, D_list, idxs, rel_err = start_band(
    model, wh, ids_chunks, pos_chunks,
    r=4096, r_layer=1536, g=256, levels=16, cyclic=True, sinks=4, device='cpu')
print(f'init rel_err {rel_err:.4f}', flush=True)

kv_dim = 2 * H_kv * d
pair = CodecPair(L, 4096, 1536, kv_dim)
with torch.no_grad():
    for l in range(L):
        pair.E[l].copy_(E_list[l])
        pair.D[l].copy_(D_list[l])

# multi-step training at small T — mechanics validation not quality
src = [wiki[:200000]]
losses = []
t0 = time.time()
def log_fn(d):
    print(d, flush=True)
curve = train_loop(model, pair, wh, idxs, src, steps=30, lr=1e-3, total=1000,
                   device='cpu', log_fn=log_fn, T=256)
print(f'curve: {[round(x,3) for x in curve]}', flush=True)
print(f'in {time.time()-t0:.0f}s', flush=True)
decreasing = curve[-1] < curve[0]
finite = all(np.isfinite(curve))
print(f'first {curve[0]:.4f} last {curve[-1]:.4f} decreasing {decreasing}', flush=True)
print('MULTISTEP-' + ('OK' if decreasing and finite else 'FAIL'), flush=True)
