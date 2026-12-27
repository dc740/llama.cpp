"""subset-layer (hybrid wiring) validation:
1. INVARIANT: codec_layers=None but bypassing ALL layers -> student == teacher,
   KL ~ 0 from step 0 (proves exact-kv path reduces correctly)
2. SUBSET: muse-pattern 1-in-4 codec layers trains — loss decreases
"""
import sys
sys.path.insert(0, '/home/dc/src/llama.cpp/tools/kvbits')
import torch, time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_codec import (CodecPair, Whitening, calibrate_whitening, start_band,
                         band_indices, train_loop, train_step, wiki_tokens)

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
cal_ids = [wiki[i*200:(i+1)*200+200] for i in range(3)]
print('calibrating...', flush=True)
calibrate_whitening(model, wh, cal_ids, 'cpu')

chunk = 512
ids_chunks = [wiki[:chunk]]
pos_chunks = [torch.arange(chunk)]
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
pair.E = torch.nn.ParameterList(pair.E)
pair.D = torch.nn.ParameterList(pair.D)

T = 256
ids = wiki[100000:100000+T]
pos = torch.arange(T)

# test 1: zero-codec invariant — bypass all layers
print('test 1: zero-codec invariant...', flush=True)
loss0 = train_step(model, pair, wh, idxs, ids, pos, codec_layers=[], backward=False)
print(f'zero-codec loss: {loss0:.6f}', flush=True)
invariant_ok = loss0 < 0.01
print('INVARIANT-' + ('OK' if invariant_ok else 'FAIL'), flush=True)

# test 2: muse-pattern subset — every 4th layer starting at 3
subset = list(range(3, 36, 4))
print(f'test 2: subset training on {len(subset)} layers {subset[:5]}...', flush=True)
losses = []
t0 = time.time()
curve = train_loop(model, pair, wh, idxs, [wiki[:200000]], steps=15, lr=1e-3,
                   total=1000, device='cpu', log_fn=lambda d: None, T=T,
                   codec_layers=subset)
print(f'subset curve: first {curve[0]:.4f} last {curve[-1]:.4f} in {time.time()-t0:.0f}s', flush=True)
decreasing = curve[-1] < curve[0] and all(np.isfinite(curve))
print('SUBSET-' + ('OK' if decreasing else 'FAIL'), flush=True)
