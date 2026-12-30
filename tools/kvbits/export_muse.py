"""Export a trained muse KV codec checkpoint into the llama.cpp deployment artifact.

Reads a training checkpoint (torch.save of a CodecPair + whitening frame, as
written by train_muse.py) and writes the folded deployment form defined in the
KVBits paper eq. (4)-(6):

- W_K,l,h = log2e/(sqrt(d)*w_K,l) * L_K,l,h^-1 * D_K,l,h^T      [d, r_layer]
- W_V,l,h = 1/w_V,l * D_V,l,h * L_V,l,h^-1                      [r_layer, d]
- c_K,l,h^f, c_V,l,h^f: folded key/value biases per kv head
- E_f,l: encoder with whitening matrices and scales folded in    [kv_dim, r_layer]
- e_bias: -sum_l scatter_I_l(b_l), b_l folding the whitening key means and
  column centers into one r-wide encoder bias

W_K columns and W_V rows are reordered to the [even | odd] layout the decode
kernels see after nibble unpacking (DECODE-SPEC.md step 2), so the artifact is
directly consumable. E_f stays in natural variable order; the encoder packs
after quantization.

The artifact also carries per-head fp32 peak scales for fp16 storage of every
matrix (paper: per-head fp32 peak scale preserves full accuracy), the band
layout table, and the serving constants (sinks, window, flush block, levels).

Muse codec layers are NoPE, so the whitening key mean is position-independent
and folds exactly into b_l / e_bias. A RoPE model would need per-position
handling at encode time instead (not implemented here).

--validate runs the correctness gate inside the training environment:
the folded encode/decode is rebuilt from the exported tensors only and
compared against the direct training path (train_codec.layer_target ->
encode -> quantize -> decode) on synthetic data.

Usage (CPU-only, inside the training container):
  python export_muse.py --ckpt /work/runs/museg.pt \
      --out /work/runs/museg.export.pt --config /work/muse-hf/config.json --validate
"""
import argparse
import json
import os
import sys

import torch

LOG2E = 1.4426950408889634

SINKS = 4
WINDOW = 128
FLUSH_BLOCK = 16


# ---------------------------------------------------------------- band layout
# Same math as train_codec.band_slices (the active definition) - this is the
# clean-room copy; --validate cross-checks it against the training module.
def band_slices(L, r, r_layer, g, cyclic):
    """per-layer band (g, start, b) in VARIABLE units; global [0, g), local
    [start, start + b) wrapping within [g, r)."""
    if r_layer >= r:
        return [(r, r, 0)] * L
    b = r_layer - g
    local_len = r - g
    assert g % 64 == 0 and b % 64 == 0 and local_len - b >= 0
    if cyclic:
        return [(g, g + (round(l * local_len / max(1, L) / 64) * 64) % local_len, b)
                for l in range(L)]
    return [(g, g + round(l * (local_len - b) / max(1, L - 1) / 64) * 64, b)
            for l in range(L)]


def scatter_index(g, start, b, r):
    """variable indices of one layer's band, natural (byte-major) order."""
    idx = list(range(g))
    for i in range(b):
        idx.append(g + (start - g + i) % (r - g))
    return torch.tensor(idx, dtype=torch.int32)


def byte_slice_index(g, start, b, r):
    """packed-byte indices the layer reads: global bytes [0, g/2) then band
    bytes, wrapping within [g/2, r/2). Mirrors harness layer_slice()."""
    g2, b2, stride = g // 2, b // 2, r // 2
    s2 = start // 2
    local = stride - g2
    out = list(range(g2))
    for j in range(b2):
        out.append(g2 + (s2 - g2 + j) % local)
    return torch.tensor(out, dtype=torch.int32)


def quantize_odd(h, levels=16):
    """round to the 16 odd levels {-15..15}, same formula as training."""
    top = levels - 1
    return (2 * torch.round((h + top) / 2) - top).clamp(-top, top)


def pack_nibbles(z):
    """z [T, r] odd levels -> bytes [T, r/2], even coords in the low nibble."""
    top = z.abs().max().item()
    assert top <= 15.0, "codes out of int4 range"
    T, r = z.shape
    ev = ((z[:, 0::2] + 15) / 2).round().to(torch.uint8)
    od = ((z[:, 1::2] + 15) / 2).round().to(torch.uint8)
    return ev | (od << 4)


def unpack_nibbles(byte):
    """bytes [T, r/2] -> odd levels [T, r] in natural variable order."""
    ev = (byte & 15).to(torch.float32) * 2 - 15
    od = (byte >> 4).to(torch.float32) * 2 - 15
    T, half = byte.shape
    z = torch.empty(T, 2 * half, device=byte.device)
    z[:, 0::2] = ev
    z[:, 1::2] = od
    return z


# ------------------------------------------------------------------ folding
def load_checkpoint(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    assert isinstance(sd, dict) and 'E' in sd and 'D' in sd and 'wh' in sd, \
        'not a codec training checkpoint'
    return sd


def wh_lists(sd, L):
    """checkpoint wh dicts (keyed by str(layer), codec layers only) -> lists
    indexed by int layer, zeros elsewhere - same shape as the Whitening class
    the training loop used."""
    w = sd['wh']
    out = {}
    for key in ('mu', 'Lk', 'Lv', 'Lik', 'Liv', 'c'):
        d = w[key]
        base = d[sorted(d.keys(), key=int)[0]]
        out[key] = [d[str(l)] if str(l) in d else torch.zeros_like(base)
                    for l in range(L)]
    out['wk'] = [w['wk'].get(str(l), 1.0) for l in range(L)]
    out['wv'] = [w['wv'].get(str(l), 1.0) for l in range(L)]
    return out


def fold(sd, sinks, window, flush_block, model_name, config):
    L = len(sd['E'])
    codec = sorted(sd['codec_layers'])
    r, r_layer, g, levels = sd['r'], sd['r_layer'], sd['g'], sd['levels']
    cyclic = sd.get('cyclic', True)

    E = [t.float() for t in sd['E']]
    D = [t.float() for t in sd['D']]
    kv_dim = E[codec[0]].shape[0]          # 2 * H_kv * d
    wh = wh_lists(sd, L)
    mu0 = wh['mu'][codec[0]]
    H, d = mu0.shape                        # H_kv, head dim
    assert 2 * H * d == kv_dim
    scale2 = LOG2E / (d ** 0.5)

    # optional model config for H_q / sliding window metadata
    H_q = None
    if config:
        with open(config) as f:
            tc = json.load(f)
        tc = tc.get('text_config', tc)
        H_q = tc.get('num_attention_heads')
    G = H_q // H if H_q else None

    slices = band_slices(L, r, r_layer, g, cyclic)
    var_idx = [scatter_index(g, s, b, r) for g, s, b in slices]
    byte_idx = [byte_slice_index(g, s, b, r) for g, s, b in slices]

    n = len(codec)
    WK = torch.zeros(n, H, d, r_layer)
    WV = torch.zeros(n, H, r_layer, d)
    cK_f = torch.zeros(n, H, d)
    cV_f = torch.zeros(n, H, d)
    E_f = torch.zeros(n, kv_dim, r_layer)
    enc_bias = torch.zeros(n, r_layer)
    mu_out = torch.zeros(n, H, d)

    for i, l in enumerate(codec):
        wk, wv = wh['wk'][l], wh['wv'][l]
        Lk, Lv = wh['Lk'][l], wh['Lv'][l]
        Lik, Liv = wh['Lik'][l], wh['Liv'][l]
        mu, c = wh['mu'][l], wh['c'][l]

        # paper eq. (4) plus the folded biases, per kv head. The whitening
        # inverse L_K^-1 is applied as Lik^T: the training decode computes
        # k = y @ Lik (right-multiply), so the query fold q^T (z D_K) Lik
        # equals q @ (Lik^T D_K^T) z^T exactly. For the symmetric Lik the
        # training builds (sqrt_metric), Lik^T == Lik and this is the paper's
        # L_K^-1 D_K^T verbatim.
        for h in range(H):
            dk = D[l][:, h * d:(h + 1) * d]            # [r_layer, d] K block
            dv = D[l][:, H * d + h * d:H * d + (h + 1) * d]
            WK[i, h] = (scale2 / wk) * (Lik[h].t() @ dk.T)
            WV[i, h] = (1.0 / wv) * (dv @ Liv[h])
            cK_f[i, h] = (scale2 / wk) * (Lik[h].t() @ c[h * d:(h + 1) * d])
            cV_f[i, h] = (1.0 / wv) * (c[H * d + h * d:H * d + (h + 1) * d] @ Liv[h])
            mu_out[i, h] = mu[h]

        # whitening folded into the encoder: x @ F @ E with F = blockdiag over
        # heads of (wk*Lk for K, wv*Lv for V); the whitening mean term and the
        # column center fold into a per-layer bias (NoPE: mu is constant)
        F = torch.zeros(kv_dim, kv_dim)
        for h in range(H):
            F[h * d:(h + 1) * d, h * d:(h + 1) * d] = wk * Lk[h]
            F[H * d + h * d:H * d + (h + 1) * d,
              H * d + h * d:H * d + (h + 1) * d] = wv * Lv[h]
        E_f[i] = F @ E[l]
        m = torch.cat([(wk * (mu[h] @ Lk[h])) for h in range(H)] +
                      [torch.zeros(d) for _ in range(H)])
        enc_bias[i] = (m + c) @ E[l]

    # deploy the decode side in [even | odd] order: byte j holds variables
    # 2j (low nibble) and 2j+1 (high nibble); the unpacked row is
    # [all evens | all odds]. The band's natural variable order is byte-major
    # (2b0, 2b0+1, 2b1, 2b1+1, ...), so this is the fixed deinterleave below.
    half = r_layer // 2
    perm = torch.cat([2 * torch.arange(half), 2 * torch.arange(half) + 1])
    for i in range(n):
        WK[i] = WK[i][:, :, perm]
        WV[i] = WV[i][:, perm, :]

    # e_bias over the full r-wide shared code
    e_bias = torch.zeros(r)
    for i, l in enumerate(codec):
        e_bias.index_add_(0, var_idx[l].to(torch.long), -enc_bias[i])

    band = {
        'g': g,
        'b': r_layer - g,
        'starts': torch.tensor([slices[l][1] for l in codec], dtype=torch.int32),
        'stride': r // 2,
        'g2': g // 2,
        'b2': (r_layer - g) // 2,
        's2': torch.tensor([slices[l][1] // 2 for l in codec], dtype=torch.int32),
        'var_idx': torch.stack([var_idx[l] for l in codec]),
        'byte_idx': torch.stack([byte_idx[l] for l in codec]),
    }

    def fp16_with_peak(t, dims):
        peak = t.abs().amax(dim=dims).clamp_min(1e-30)
        return (t / peak.view(*peak.shape, *([1] * (t.dim() - peak.dim())))).half(), peak

    WK_f16, WK_peak = fp16_with_peak(WK, (2, 3))   # per (layer, head)
    WV_f16, WV_peak = fp16_with_peak(WV, (2, 3))
    E_f16, E_peak = fp16_with_peak(E_f, (1, 2))    # per layer

    meta = {
        'export_format': 1,
        'model': model_name,
        'source_step': int(sd.get('step', 0)),
        'n_layer': L,
        'H_q': H_q,
        'H_kv': H,
        'd': d,
        'G': G,
        'codec_layers': codec,
        'r': r,
        'r_layer': r_layer,
        'g': g,
        'levels': levels,
        'cyclic': cyclic,
        'sinks': sinks,
        'window': window,
        'flush_block': flush_block,
        'scale2': float(scale2),
        'codec_bytes_per_token': r // 2,
        'rope': 'none',  # muse codec layers are NoPE; R_p mu == mu
    }

    return {
        'meta': meta,
        'band': band,
        'WK': {'f32': WK, 'f16': WK_f16, 'peak': WK_peak},
        'WV': {'f32': WV, 'f16': WV_f16, 'peak': WV_peak},
        'E_f': {'f32': E_f, 'f16': E_f16, 'peak': E_peak},
        'enc_bias': enc_bias,   # per codec layer, r_layer wide
        'e_bias': e_bias,       # r wide, already scatter-summed
        'cK_f': cK_f,
        'cV_f': cV_f,
        'mu': mu_out,
    }


# ---------------------------------------------------------------- validation
def find_train_codec(ckpt_path):
    """locate the training module next to the checkpoint (--validate needs it)."""
    for base in (os.path.dirname(os.path.abspath(ckpt_path)),
                 os.path.dirname(os.path.abspath(__file__)),
                 os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path)))):
        if os.path.exists(os.path.join(base, 'train_codec.py')):
            return base
    return None


def validate(export, sd, T, seed, train_dir):
    """correctness gate: rebuild the codec encode+decode from the exported
    folded tensors only and compare against the direct training path."""
    sys.path.insert(0, train_dir)
    import train_codec as tc

    torch.manual_seed(seed)
    meta, band = export['meta'], export['band']
    L = meta['n_layer']
    codec = meta['codec_layers']
    H, d = meta['H_kv'], meta['d']
    r, r_layer, g = meta['r'], meta['r_layer'], meta['g']
    levels = meta['levels']
    scale2 = meta['scale2']

    # cross-check band math against the training module
    slices = tc.band_slices(L, r, r_layer, g, cyclic=meta['cyclic'])
    idxs = tc.band_indices(slices, torch.device('cpu'), r=r)
    for i, l in enumerate(codec):
        mine = band['var_idx'][i].long()
        ref = idxs[l]
        assert mine.shape == ref.shape and bool((mine == ref).all()), \
            f'band mismatch on layer {l}'
        assert int(band['starts'][i]) == slices[l][1], f'start mismatch layer {l}'

    # the folding relies on sqrt_metric's symmetric Lik; report the margin
    asym = max((sd['wh']['Lik'][str(l)].transpose(-1, -2)
                - sd['wh']['Lik'][str(l)]).abs().max().item() for l in codec)
    print(f'  whitening inverse symmetry: max |Lik - Lik^T| = {asym:.3e}')

    # training-side state as lists, same as train_muse.py used
    whd = wh_lists(sd, L)
    wh = type('Wh', (), {})()
    wh.H, wh.d = H, d
    wh.theta = 0.0
    wh.c = whd['c']
    wh.mu = whd['mu']
    wh.Lk = whd['Lk']
    wh.Lv = whd['Lv']
    wh.Lik = whd['Lik']
    wh.Liv = whd['Liv']
    wh.wk = whd['wk']
    wh.wv = whd['wv']
    pair = type('Pair', (), {})()
    pair.D = [t.float() for t in sd['D']]

    k = torch.randn(T, H, d)
    v = torch.randn(T, H, d)
    pos = torch.zeros(T, dtype=torch.long)

    # direct path: layer_target -> center -> encode -> quantize -> decode
    ys = {}
    for l in codec:
        y = tc.layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                            wh.wk[l], wh.wv[l], wh.theta, wh.d, use_rope=False)
        ys[l] = y - wh.c[l]
    h = torch.zeros(T, r)
    for l in codec:
        h.index_add_(1, idxs[l], ys[l] @ sd['E'][l].float())
    z = tc.quantize_odd(h, levels)

    khat, vhat = {}, {}
    for l in codec:
        khat[l], vhat[l] = tc.whiten_decode(l, z, pair, idxs, wh, pos,
                                            use_rope=False)

    # folded path: exported tensors only
    x = torch.cat([k.reshape(T, -1), v.reshape(T, -1)], 1)   # [T, kv_dim]
    h_f = torch.zeros(T, r)
    for i, l in enumerate(codec):
        h_f.index_add_(1, idxs[l], x @ export['E_f']['f32'][i])
    h_f += export['e_bias']
    z_f = tc.quantize_odd(h_f, levels)

    # packed round trip
    zp = pack_nibbles(z_f)
    z_unpack = unpack_nibbles(zp)
    pack_ok = bool((z_unpack == z_f).all())

    print(f'  encode: max|h_f - h| = {(h_f - h).abs().max().item():.3e} '
          f'(rel {(h_f - h).abs().max().item() / h.abs().max().item():.3e})')
    zmatch = float((z_f == z).float().mean())
    print(f'  quantized codes: {zmatch * 100:.4f}% identical, '
          f'max|z_f - z| = {(z_f - z).abs().max().item():.1f}')
    print(f'  nibble pack/unpack round trip exact: {pack_ok}')

    # decode side: per kv head, random query through folded W_K vs direct khat
    q = torch.randn(d)
    score_err = 0.0
    value_err = 0.0
    worst_score = worst_value = (0, None)
    for i, l in enumerate(codec):
        bi = band['byte_idx'][i].long()
        z_ord = torch.cat([z[:, 2 * bi], z[:, 2 * bi + 1]], 1)  # [T, r_layer]
        for hh in range(H):
            qt = q @ export['WK']['f32'][i, hh]                  # [r_layer]
            s_f = qt @ z_ord.T + q @ export['cK_f'][i, hh] + scale2 * (q @ export['mu'][i, hh])
            s_d = scale2 * (q @ khat[l][:, hh, :].T)
            e = (s_f - s_d).abs().max().item() / (s_d.abs().max().item() + 1e-6)
            if e > score_err:
                score_err, worst_score = e, (l, hh)

            p = torch.softmax(s_f, 0)                           # [T]
            u = p @ z_ord                                        # [r_layer]
            o_f = u @ export['WV']['f32'][i, hh] + p.sum() * export['cV_f'][i, hh]
            o_d = p @ vhat[l][:, hh, :]
            e = (o_f - o_d).abs().max().item() / (o_d.abs().max().item() + 1e-6)
            if e > value_err:
                value_err, worst_value = e, (l, hh)

    print(f'  folded scores:  max rel err {score_err:.3e} (layer {worst_score[0]}, head {worst_score[1]})')
    print(f'  folded values:  max rel err {value_err:.3e} (layer {worst_value[0]}, head {worst_value[1]})')

    # fp16 + peak scale packing accuracy
    for name in ('WK', 'WV', 'E_f'):
        e = (export[name]['f16'].float() * export[name]['peak'].view(
            *export[name]['peak'].shape, *([1] * (export[name]['f32'].dim() - export[name]['peak'].dim())))
             - export[name]['f32']).abs().max().item() / export[name]['f32'].abs().max().item()
        print(f'  fp16 packing {name}: max rel err {e:.3e}')

    ok = (score_err < 1e-4 and value_err < 1e-4 and pack_ok
          and (h_f - h).abs().max().item() / h.abs().max().item() < 1e-5
          and zmatch >= 0.99)
    print('EXPORT-VALIDATION: PASS' if ok else 'EXPORT-VALIDATION: FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='training checkpoint (museg.pt)')
    ap.add_argument('--out', required=True, help='deployment artifact output path')
    ap.add_argument('--config', default='', help='optional model config.json for H_q metadata')
    ap.add_argument('--model', default='muse-glimmer', help='model name recorded in the artifact')
    ap.add_argument('--validate', action='store_true', help='run the in-container correctness gate')
    ap.add_argument('--val-tokens', type=int, default=64)
    ap.add_argument('--val-seed', type=int, default=1234)
    ap.add_argument('--sinks', type=int, default=SINKS)
    ap.add_argument('--window', type=int, default=WINDOW)
    ap.add_argument('--flush-block', type=int, default=FLUSH_BLOCK)
    a = ap.parse_args()

    print(f'loading checkpoint {os.path.basename(a.ckpt)} ...', flush=True)
    sd = load_checkpoint(a.ckpt)
    print(f'step {sd.get("step", 0)}: r={sd["r"]} r_layer={sd["r_layer"]} '
          f'g={sd["g"]} levels={sd["levels"]} '
          f'codec_layers={sd["codec_layers"]}', flush=True)

    print('folding ...', flush=True)
    export = fold(sd, a.sinks, a.window, a.flush_block, a.model, a.config or None)

    meta, band = export['meta'], export['band']
    print(f'geometry: n_layer={meta["n_layer"]} H_q={meta["H_q"]} '
          f'H_kv={meta["H_kv"]} d={meta["d"]} G={meta["G"]}', flush=True)
    print('band table (variables; byte view = values / 2):', flush=True)
    for i, l in enumerate(meta['codec_layers']):
        s = int(band['starts'][i])
        bi = band['byte_idx'][i]
        wrap = 'wrap' if int(band['s2'][i]) + band['b2'] > band['stride'] else 'open'
        print(f'  layer {l:3d}: g={band["g"]:3d} start={s:3d} b={band["b"]:3d} '
              f'bytes [{int(bi[0]):3d}..{int(bi[0]) + band["g2"]}) + '
              f'[{int(bi[band["g2"]]):3d}..{int(bi[band["g2"]]) + band["b2"]}) {wrap}',
              flush=True)

    if a.validate:
        print('validation (CPU, synthetic):', flush=True)
        train_dir = find_train_codec(a.ckpt)
        if train_dir is None:
            print('ERROR: train_codec.py not found next to the checkpoint - '
                  'cannot validate', file=sys.stderr)
            sys.exit(1)
        ok = validate(export, sd, a.val_tokens, a.val_seed, train_dir)
        if not ok:
            sys.exit(1)

    torch.save(export, a.out)
    print(f'wrote {os.path.basename(a.out)}', flush=True)
    print(json.dumps(meta, default=lambda o: list(o) if isinstance(o, torch.Tensor) else o,
                     indent=2), flush=True)


if __name__ == '__main__':
    main()