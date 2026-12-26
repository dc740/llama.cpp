import sys
sys.path.insert(0, '/home/dc/src/llama.cpp/tools/kvbits')
import torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_codec import (CodecPair, Whitening, scatter_index, train_step)

torch.set_num_threads(32)
torch.manual_seed(0)
print('loading model...', flush=True)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='eager').eval()
for p in model.parameters():
    p.requires_grad_(False)

T = 256
ids = tok('The quick brown fox jumps over the lazy dog. ' * 20,
          return_tensors='pt').input_ids[0][:T]
T = len(ids)
pos = torch.arange(T)
L, r, r_layer, g = 36, 4096, 1536, 256
H_kv, d, theta = 8, 128, 1e6
kv_dim = 2 * H_kv * d
pair = CodecPair(L, r, r_layer, kv_dim)
# init: small random E/D (true init is pinv of W — smoke cares about gradients not quality)
with torch.no_grad():
    for l in range(L):
        pair.E[l].normal_(0, 0.01)
        pair.D[l].normal_(0, 0.01)
idxs = [scatter_index(g, g + (l * 64) % (r - r_layer), r_layer - g, r) for l in range(L)]
wh = Whitening(L, H_kv, d, theta, 'cpu')
print('running one training step (teacher + student + KL)...', flush=True)
t0 = time.time()
loss = train_step(model, pair, wh, idxs, ids, pos)
print(f'loss {float(loss):.4f} in {time.time()-t0:.0f}s', flush=True)
print('backward...', flush=True)
t0 = time.time()
loss.backward()
print(f'backward in {time.time()-t0:.0f}s', flush=True)
gE = [float(p.grad.abs().sum()) if p.grad is not None else -1 for p in pair.E[:3]]
gD = [float(p.grad.abs().sum()) if p.grad is not None else -1 for p in pair.D[:3]]
print('E grad sums (first 3 layers):', [f'{x:.3e}' for x in gE])
print('D grad sums (first 3 layers):', [f'{x:.3e}' for x in gD])
ok = all(x > 0 for x in gE + gD) and not torch.isnan(loss)
print('TRAINSTEP-' + ('OK' if ok else 'FAIL'))
