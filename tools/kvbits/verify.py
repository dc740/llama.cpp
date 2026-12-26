"""Verify captures by recomputing decode math from DECODE-SPEC.md in numpy
fp64 and comparing against out_ref. Doubles as the executable draft of the
spec — any mismatch means the spec misreads the oracle, fix BEFORE writing C++.
Zero oracle imports: pure numpy + manifest. This is the clean-room proof.

Usage: python3 verify.py CAPTUREDIR
"""
import sys, os, json
import numpy as np

capdir = sys.argv[1]
with open(os.path.join(capdir, 'manifest.json')) as f:
    man = json.load(f)

def load(entry):
    path = os.path.join(capdir, entry['file'])
    dt = np.dtype(entry['dtype'])
    arr = np.fromfile(path, dtype=dt)
    return arr.reshape(entry['shape']).astype(np.float64) if dt != np.uint8 else arr.reshape(entry['shape'])

cm = man['codec']
H_q, H_kv, d, r_layer = cm['H_q'], cm['H_kv'], cm['d'], cm['r_layer']
g = H_q // H_kv
scale = 1.4426950408889634 / np.sqrt(d)
theta = cm['theta']

def layer_slice(zp, g2, s2, r_layer):
    """extract layer's [evens|odds] byte slice from packed rows [n, stride]"""
    b2 = r_layer // 2 - g2
    stride = zp.shape[1]
    parts = []
    if g2: parts.append(zp[:, :g2])
    if b2:
        if s2 + b2 > stride:
            first = stride - s2
            parts.append(zp[:, s2:stride])
            parts.append(zp[:, g2:g2 + (b2 - first)])
        else:
            parts.append(zp[:, s2:s2 + b2])
    return np.concatenate(parts, axis=1)

def decode_spec(q, zp, kx, vx, rope_m, const):
    """fp64 implementation of DECODE-SPEC.md. q [H_q,d], zp [n,stride] u8,
    kx/vx [H_kv,n_e,d], rope_m [n,H_kv,d]. Returns out [H_q,d]."""
    q_hkv = q.reshape(H_kv, g, d)
    qh = (q_hkv * const['sK'][:, None, None]) @ const['WK']   # [H_kv,g,r_layer]
    qh = qh.reshape(H_q, r_layer)
    zsl = layer_slice(zp, const['g2'], const['s2'], r_layer)
    evens = (zsl & 15).astype(np.float64) * 2 - 15
    odds = (zsl >> 4).astype(np.float64) * 2 - 15
    z_ord = np.concatenate([evens, odds], axis=1)             # [n, r_layer]
    n = zp.shape[0]
    kvh = np.arange(H_q) // g
    s_code = qh @ z_ord.T                                     # [H_q, n]
    s_code = s_code + (q_hkv * const['cK_f'][:, None, :]).sum(-1).reshape(H_q, 1)
    rope_term = np.einsum('hd,nhd->hn', q * scale, rope_m[:, kvh])
    s_code = s_code + rope_term
    s_ex = ((q * scale).reshape(H_kv, g, d) @ kx.transpose(0, 2, 1)).reshape(H_q, -1)
    s_all = np.concatenate([s_code, s_ex], axis=1)
    p = np.exp2(s_all - s_all.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    p_c, p_e = p[:, :n], p[:, n:]
    u = p_c @ z_ord                                           # [H_q, r_layer]
    oc = ((u.reshape(H_kv, g, r_layer) @ const['WV']) * const['sV'][:, None, None]).reshape(H_q, d)
    oc = oc + p_c.sum(axis=1, keepdims=True) * const['cV_f'][kvh]
    oe = (p_e.reshape(H_kv, g, -1) @ vx).reshape(H_q, d)
    return oc + oe

worst = 0.0; ncap = 0
for cap in man['captures']:
    li = str(cap['layer'])
    lc = cm['layers'][li]
    const = {'g2': lc['g2'], 's2': lc['s2']}
    for name in ['WK', 'WV', 'sK', 'sV', 'cK_f', 'cV_f', 'mu']:
        const[name] = load(lc['tensors'][name])
    q = load(cap['tensors']['q']); zp = load(cap['tensors']['zp'])
    kx = load(cap['tensors']['kx']); vx = load(cap['tensors']['vx'])
    rope_m = load(cap['tensors']['rope_m']); ref = load(cap['tensors']['out_ref'])
    out = decode_spec(q, zp, kx, vx, rope_m, const)
    adiff = np.abs(out - ref).max()
    rdiff = (np.abs(out - ref) / (np.abs(ref) + 1e-6)).max()
    cos = float((out * ref).sum() / (np.linalg.norm(out) * np.linalg.norm(ref) + 1e-12))
    worst = max(worst, adiff); ncap += 1
    print(f"{cap['tag']:28s} maxabs={adiff:.3e} maxrel={rdiff:.3e} cos={cos:.8f}")
print(f'VERIFY-{"OK" if worst < 1e-3 else "FAIL"} worst={worst:.3e} over {ncap} captures')
