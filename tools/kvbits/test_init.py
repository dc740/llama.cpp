import sys
sys.path.insert(0, '/home/dc/src/llama.cpp/tools/kvbits')
import torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_codec import Whitening, calibrate_whitening, start_band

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

# calibration sequences: varied text, modest length
texts = [
    'The quick brown fox jumps over the lazy dog. ' * 15,
    'In the beginning was the Word, and the Word was with God. ' * 12,
    'def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n' * 6,
]
ids_list = [tok(t, return_tensors='pt').input_ids[0][:256] for t in texts]
print('calibrating whitening...', flush=True)
calibrate_whitening(model, wh, ids_list, 'cpu')
print('mu[0] norm', float(wh.mu[0].norm()), 'c[0] norm', float(wh.c[0].norm()), flush=True)

# reduced-scale init validation: 2 chunks of 1024 at different position offsets
print('building init chunks...', flush=True)
filler = 'The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. ' * 30
base = tok(filler, return_tensors='pt').input_ids[0]
chunk = 1024
c1 = base[:chunk]
c2full = base[chunk:]
c2 = c2full[:chunk] if len(c2full) >= chunk else c1  # fall back to reuse if short
c2 = c2[:chunk] if len(c2) >= chunk else c2
ids_chunks = [c1, c2]
pos_chunks = [torch.arange(len(c1)), torch.arange(len(c2)) + 1024]
print('chunk sizes', [len(c) for c in ids_chunks], flush=True)

t0 = time.time()
E_list, D_list, idxs, rel_err = start_band(
    model, wh, ids_chunks, pos_chunks,
    r=4096, r_layer=1536, g=256, levels=16, cyclic=True, sinks=4, device='cpu')
print(f'start_band rel_err {rel_err:.4f} in {time.time()-t0:.0f}s', flush=True)
print('E[0] shape', tuple(E_list[0].shape), 'D[0] shape', tuple(D_list[0].shape))
print('E[0] absmean', float(E_list[0].abs().mean()), 'D[0] absmean', float(D_list[0].abs().mean()))
ok = rel_err < 1.0 and all(torch.isfinite(e).all() for e in E_list[:3])
print('INIT-' + ('OK' if ok else 'FAIL'), flush=True)
