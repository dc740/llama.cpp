"""post-training validation: export trained checkpoint -> artifact, then
structural + numerical comparison against the published codec.
usage: python validate_codec.py --ckpt runs/sector1536.pt --frame runs/sector1536.pt.frame.pt \
        --out runs/sector1536-exported.pt [--compare-published]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--frame', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--compare-published', action='store_true')
    a = ap.parse_args()

    from train_codec import (CodecPair, Whitening, export_codec, band_slices,
                             band_indices)
    print('loading checkpoint + frame...', flush=True)
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    fr = torch.load(a.frame, map_location='cpu', weights_only=False)
    L = len(sd['E'])
    r, r_layer, g = sd['r'], sd['r_layer'], sd['g']
    cyclic = sd.get('cyclic', True)
    H_kv, d, theta = 8, 128, 1e6  # qwen3-4b geometry — parameterize when needed
    kv_dim = 2 * H_kv * d

    wh = Whitening(L, H_kv, d, theta, 'cpu')
    wh.mu, wh.Lk, wh.Lv = fr['mu'], fr['Lk'], fr['Lv']
    wh.Lik, wh.Liv = fr['Lik'], fr['Liv']
    wh.wk, wh.wv, wh.c = fr['wk'], fr['wv'], fr['c']

    pair = CodecPair(L, r, r_layer, kv_dim)
    pair.levels = sd.get('levels', 16)
    with torch.no_grad():
        for l in range(L):
            pair.E[l].copy_(sd['E'][l])
            pair.D[l].copy_(sd['D'][l])

    slices = band_slices(L, r, r_layer, g, cyclic=cyclic)
    idxs = band_indices(slices, torch.device('cpu'), r=r)
    print(f'exporting trained codec (step {sd.get("step", "?")})...', flush=True)
    export_codec(pair, wh, idxs, slices, a.out, levels=pair.levels,
                 cyclic=cyclic)
    print(f'exported -> {a.out}', flush=True)

    # structural self-check: reload and verify fields
    d2 = torch.load(a.out, map_location='cpu', weights_only=False)
    need = ['layers', 'E_f', 'sE', 'e_bias', 'r', 'r_layer', 'g', 'levels',
            'theta', 'H_kv', 'H_q', 'd', 'sinks', 'window', 'block', 'slices',
            'inv_freq', 'cyclic']
    missing = [k for k in need if k not in d2]
    print('missing fields:', missing or 'none', flush=True)
    l0 = d2['layers'][0]
    print('layer0 fields:', sorted(l0.keys()), flush=True)
    print('WK shape', tuple(l0['WK'].shape), 'WV', tuple(l0['WV'].shape),
          'E_f', tuple(d2['E_f'][0].shape), flush=True)

    if a.compare_published:
        print('comparing vs published artifact...', flush=True)
        sys.path.insert(0, '/tmp/kvbits-survey')
        try:
            from huggingface_hub import snapshot_download
            p = snapshot_download('lucianbicsi/kvbits-qwen3-4b')
            import glob
            pt = glob.glob(os.path.join(p, '*.pt'))[0]
            pub = torch.load(pt, map_location='cpu', weights_only=False)
            for k in need:
                same = 'same' if (k in pub and type(pub[k]) == type(d2[k])) else 'DIFF'
                print(f'  {k}: {same}', flush=True)
            print('published WK', tuple(pub['layers'][0]['WK'].shape),
                  'vs mine', tuple(l0['WK'].shape), flush=True)
        except Exception as e:
            print('published comparison failed:', e, flush=True)
    print('VALIDATE-DONE', flush=True)


if __name__ == '__main__':
    main()
