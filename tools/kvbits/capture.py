"""Capture real decode-step tensors from the oracle for the frozen-artifact
harness. Runs oracle-side (external checkout on sys.path). Artifacts are DATA
derived from oracle behavior — never oracle code — and live OUTSIDE the repo
(NFS/internal), referenced by the harness via path config.

Usage: python capture.py OUTDIR
"""
import sys, os, json
sys.path.insert(0, os.environ.get('KVBITS_ORACLE', '/tmp/kvbits-survey'))
import numpy as np
import torch
import kvbits
from kvbits.cache import KVBitsCache, Codec
import kvbits.cache as cache_mod
from kvbits.codes import rope_offset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(int(os.environ.get('CAPTURE_THREADS', '32')))
outdir = sys.argv[1]
os.makedirs(outdir, exist_ok=True)

TARGET_LAYERS = [0, 17, 35]  # first / mid non-wrap / last wrapping
# buckets: smallest coded-n seen, mid, largest — dedup by bucket key
seen = {}

def dump_bin(path, t):
    arr = t.detach().float().cpu().numpy() if t.dtype != torch.uint8 else t.detach().cpu().numpy()
    arr.astype(arr.dtype).tofile(path)
    return {'file': os.path.basename(path), 'shape': list(arr.shape), 'dtype': str(arr.dtype)}

captures = []
orig_attend = cache_mod.KVBitsCache._attend_cpu

def wrapped(self, layer_idx, bi, q, t_hi, t_lo=None):
    out = orig_attend(self, layer_idx, bi, q, t_hi, t_lo)
    lo = self.sinks if t_lo is None else t_lo
    n = t_hi - lo
    if layer_idx in TARGET_LAYERS and bi == 0:
        if n <= 32: bucket = 'boundary'
        elif 256 <= n <= 640: bucket = 'typical'
        elif n >= 1200: bucket = 'long'
        else: bucket = None
        key = (layer_idx, bucket)
        if bucket and key not in seen:
            seen[key] = n
            c = self.codec; ly = c.layers[layer_idx]
            tag = f'L{layer_idx}-{bucket}-n{n}'
            meta = {'layer': layer_idx, 'bucket': bucket, 'n_coded': n,
                    'lo': lo, 't_hi': t_hi, 'tag': tag, 'tensors': {}}
            base = os.path.join(outdir, tag)
            meta['tensors']['q'] = dump_bin(base + '.q.bin', q)
            meta['tensors']['zp'] = dump_bin(base + '.zp.bin', self.Zp[bi, lo:t_hi])
            meta['tensors']['kx'] = dump_bin(base + '.kx.bin', self.kx[layer_idx, bi])
            meta['tensors']['vx'] = dump_bin(base + '.vx.bin', self.vx[layer_idx, bi])
            pos = torch.arange(lo, t_hi)
            rm = rope_offset(ly.mu, pos, c.theta, c.d, inv_freq=c.inv_freq).transpose(0, 1)
            meta['tensors']['rope_m'] = dump_bin(base + '.rope_m.bin', rm)
            meta['tensors']['out_ref'] = dump_bin(base + '.out.bin', out)
            captures.append(meta)
            print(f'captured {tag}', flush=True)
    return out

cache_mod.KVBitsCache._attend_cpu = wrapped

print('loading model+codec...', flush=True)
kvbits.register_attention()
codec = Codec.from_pretrained('lucianbicsi/kvbits-qwen3-4b', device='cpu')
model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='kvbits').eval()
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')

# codec constants per target layer, dumped once
codec_meta = {'H_q': codec.H_q, 'H_kv': codec.H_kv, 'd': codec.d, 'r': codec.r,
              'r_layer': codec.r_layer, 'theta': codec.theta,
              'sinks': 4, 'window': 128, 'layers': {}}
for li in TARGET_LAYERS:
    ly = codec.layers[li]
    base = os.path.join(outdir, f'codec-L{li}')
    tm = {}
    for name in ['WK', 'WV', 'sK', 'sV', 'cK_f', 'cV_f', 'mu']:
        tm[name] = dump_bin(base + f'.{name}.bin', getattr(ly, name))
    codec_meta['layers'][str(li)] = {'g2': ly.g2, 's2': ly.s2, 'tensors': tm}

runs = set(os.environ.get('RUNS', 'long,medium,short').split(','))
# long run: ~2400-token prompt pushes well past the window into deep codes
filler = "The archival record continues with further documentation of the proceedings. " * 130
probe = ("Memorandum: the cobalt press lever torque is 891 newton-meters. " + filler +
         "\nRestate the torque value.\n")
ids = tok(probe, return_tensors='pt').input_ids if 'long' in runs else None
if ids is not None:
    print('prompt tokens:', ids.shape[1], flush=True)
    with torch.no_grad():
        model.generate(ids, max_new_tokens=14, past_key_values=KVBitsCache(codec, max_len=8192),
                       do_sample=False, use_cache=True)

# medium run: ~500 tokens -> coded n in typical bucket
medium = tok("Inventory ledger entry, batch records follow. " * 70 + "\nSummarize:\n", return_tensors='pt').input_ids
if 'medium' in runs:
    print('medium prompt tokens:', medium.shape[1], flush=True)
    with torch.no_grad():
        model.generate(medium, max_new_tokens=10, past_key_values=KVBitsCache(codec, max_len=8192),
                       do_sample=False, use_cache=True)

# short run: barely past window — boundary bucket
short = tok("Brief note on corrosion. " * 30 + "\nContinue:\n", return_tensors='pt').input_ids
if 'short' in runs:
    print('short prompt tokens:', short.shape[1], flush=True)
    with torch.no_grad():
        model.generate(short, max_new_tokens=10, past_key_values=KVBitsCache(codec, max_len=8192),
                       do_sample=False, use_cache=True)

mpath = os.path.join(outdir, 'manifest.json')
if os.path.exists(mpath):
    with open(mpath) as f:
        prior = json.load(f)
    seen_tags = {c['tag'] for c in captures}
    captures = [c for c in prior['captures'] if c['tag'] not in seen_tags] + captures
manifest = {'captures': captures, 'codec': codec_meta,
            'conventions': {
                'zp': 'packed uint8 [n, r/2]; even var low nibble; layer slice = bytes[0:g2] + bytes[s2:s2+b2] cyclic-wrap',
                'z_ord_order': '[all evens | all odds], each *2-15',
                'rope_m': 'precomputed input [n, H_kv, d] fp32, HF rotate_half convention',
                'scores': 'log2 units, scale=log2(e)/sqrt(d)'}}
with open(os.path.join(outdir, 'manifest.json'), 'w') as f:
    json.dump(manifest, f, indent=1)
print(f'CAPTURE-OK {len(captures)} captures', flush=True)
