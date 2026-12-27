"""standalone held_out re-evaluation of a checkpoint with correct wiring.
usage: reeval.py --ckpt runs/sub400.pt --frame runs/sub400.pt.frame.pt [--codec-layers 3,7,...]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--frame', required=True)
ap.add_argument('--codec-layers', default='')
ap.add_argument('--device', default='cuda')
ap.add_argument('--t-eval', type=int, default=2048)
a = ap.parse_args()

from train_codec import (CodecPair, Whitening, band_slices, band_indices,
                         held_out, wiki_tokens, python_tokens,
                         register_fp32mem_attention, configure_attention,
                         probe_attention_dtype)
from transformers import AutoModelForCausalLM, AutoTokenizer

if a.device == 'cuda':
    adt, backends = probe_attention_dtype(torch.device('cuda'))
    configure_attention(adt, backends)
register_fp32mem_attention()

print('loading...', flush=True)
sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
fr = torch.load(a.frame, map_location='cpu', weights_only=False)
L = len(sd['E'])
H_kv, d, theta = 8, 128, 1e6
wh = Whitening(L, H_kv, d, theta, a.device)
def dev_move(x):
    if torch.is_tensor(x):
        return x.to(a.device)
    if isinstance(x, list):
        return [dev_move(y) for y in x]
    if isinstance(x, tuple):
        return tuple(dev_move(y) for y in x)
    return x

wh.mu, wh.Lk, wh.Lv = dev_move(fr['mu']), dev_move(fr['Lk']), dev_move(fr['Lv'])
wh.Lik, wh.Liv = dev_move(fr['Lik']), dev_move(fr['Liv'])
wh.wk, wh.wv, wh.c = dev_move(fr['wk']), dev_move(fr['wv']), dev_move(fr['c'])

kv_dim = 2 * H_kv * d
pair = CodecPair(L, sd['r'], sd['r_layer'], kv_dim)
pair.levels = sd.get('levels', 16)
with torch.no_grad():
    for l in range(L):
        pair.E[l].copy_(sd['E'][l])
        pair.D[l].copy_(sd['D'][l])
pair = pair.to(a.device)

slices = band_slices(L, sd['r'], sd['r_layer'], sd['g'], cyclic=sd.get('cyclic', True))
idxs = band_indices(slices, torch.device(a.device), r=sd['r'])

tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16,
    attn_implementation='fp32mem' if a.device == 'cuda' else 'eager').to(a.device).eval()
for p in model.parameters():
    p.requires_grad_(False)

src = [wiki_tokens(tok), python_tokens(tok)]
cl = [int(x) for x in a.codec_layers.split(',')] if a.codec_layers else None
print(f'evaluating (codec_layers={"subset" if cl else "all"})...', flush=True)
res = held_out(model, pair, wh, idxs, src, device=a.device, T_eval=a.t_eval,
               n=4, n_rep=2, codec_layers=cl)
print('REEVAL:', {'step': sd.get('step', '?'), **res}, flush=True)
