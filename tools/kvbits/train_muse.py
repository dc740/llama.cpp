"""muse-glimmer codec training runner — hybrid hybrid architecture:
only the 13 full-attention (NoPE) layers pass through the codec; the 39 sliding
layers are exact within their 2048 window at training T and never participate.

teacher sharded across visible GPUs with device_map=auto (bf16 ~60GB needs
3xP40). codec machinery centralized on cuda:0 — it's tiny.

usage: python train_muse.py --steps 400 --out /work/runs/muse400.pt
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('USE_HUB_KERNELS', 'NO')
import torch
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/work/muse-hf' if os.path.exists('/work/muse-hf/config.json')
                    else 'meta-models/Muse-Glimmer-1.5-30B')
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--total', type=int, default=0)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seq-len', type=int, default=2048)
    ap.add_argument('--r', type=int, default=384)
    ap.add_argument('--r-layer', type=int, default=384)
    ap.add_argument('--g', type=int, default=0)
    ap.add_argument('--levels', type=int, default=16)
    ap.add_argument('--repeat', type=int, default=512)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume', default='')
    ap.add_argument('--pos-jump', action='store_true')
    ap.add_argument('--s-pos', type=int, default=32768)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    total = a.total or a.steps

    from transformers import MuseGlimmerForConditionalGeneration, AutoTokenizer
    from train_codec import (CodecPair, Whitening, band_slices, band_indices,
                             train_loop, wiki_tokens, python_tokens,
                             register_fp32mem_attention, configure_attention,
                             probe_attention_dtype)
    from muse_adapt import (muse_lm, muse_text_config, muse_train_step,
                            muse_calibrate_whitening)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    register_fp32mem_attention()
    adt, backends = probe_attention_dtype(torch.device('cuda:0'))
    configure_attention(adt, backends)
    print(f'attention io dtype: {adt}', flush=True)

    print('loading muse sharded...', flush=True)
    t0 = time.time()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map='auto',
        use_kernels=False).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # vision tower + projector are dead weight for text-only codec training:
    # ~4GB bf16 of shard memory returned to the training budget
    for attr in ('vision_tower', 'vision_adapter', 'vision_projection'):
        mod = getattr(model.model, attr, None)
        if mod is not None:
            mod.to('cpu')
    torch.cuda.empty_cache()
    print(f'loaded in {time.time()-t0:.0f}s (vision offloaded)', flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)

    tc = muse_text_config(model)
    lm = muse_lm(model)
    L = len(lm.layers)
    H_kv, d = tc.num_key_value_heads, tc.head_dim
    full = [i for i, t_ in enumerate(tc.layer_types) if t_ == 'full_attention']
    print(f'L={L} H_kv={H_kv} d={d} codec_layers={full}', flush=True)
    assert all(tc.layer_rope_theta[l] == 0 for l in full), 'codec layers must be NoPE'

    wh = Whitening(L, H_kv, d, 500000.0, 'cuda:0')
    wh.c = [torch.zeros(2 * H_kv * d, device='cuda:0') for _ in range(L)]

    print('loading data...', flush=True)
    wiki = wiki_tokens(tok)
    py = python_tokens(tok)

    calib_path = a.out + '.frame.pt'
    if os.path.exists(calib_path):
        print('loading cached frame...', flush=True)
        sd = torch.load(calib_path, map_location='cuda:0', weights_only=False)
        for l in full:
            for key in ('mu', 'Lk', 'Lv', 'Lik', 'Liv', 'c'):
                getattr(wh, key)[l] = sd[key][str(l)].to('cuda:0')
            wh.wk[l], wh.wv[l] = sd['wk'][str(l)], sd['wv'][str(l)]
    else:
        print('building whitening frame (codec layers only)...', flush=True)
        from muse_adapt import muse_build_frame
        chunk = 2048
        offs = [0, 8192, 16384, 24576]
        ids_chunks = [wiki[off:off + chunk] for off in offs]
        pos_chunks = []
        for off in offs:
            pos = torch.arange(chunk)
            pos[4:] += off
            pos_chunks.append(pos)
        t0 = time.time()
        muse_build_frame(model, wh, ids_chunks, pos_chunks, full, device='cuda:0')
        print(f'frame built in {time.time()-t0:.0f}s', flush=True)
        torch.save({key: {str(l): getattr(wh, key)[l].cpu() for l in full}
                    for key in ('mu', 'Lk', 'Lv', 'Lik', 'Liv', 'c')} |
                   {'wk': {str(l): wh.wk[l] for l in full},
                    'wv': {str(l): wh.wv[l] for l in full}}, calib_path)

    slices = band_slices(L, a.r, a.r_layer, a.g, cyclic=True)
    idxs = band_indices(slices, torch.device('cuda:0'), r=a.r)
    kv_dim = 2 * H_kv * d
    pair = CodecPair(L, a.r, a.r_layer, kv_dim).to('cuda:0')
    pair.levels = a.levels

    init_path = a.out + '.init.pt'
    if os.path.exists(init_path):
        print('loading cached init...', flush=True)
        sd = torch.load(init_path, map_location='cuda:0', weights_only=False)
        with torch.no_grad():
            for l in full:
                pair.E[l].copy_(sd['E'][str(l)])
                pair.D[l].copy_(sd['D'][str(l)])
    else:
        print('residual-PCA init (codec layers only)...', flush=True)
        from muse_adapt import muse_start_band
        chunk = a.seq_len
        offs = [0, 8192, 16384, 24576]
        ids_chunks = [wiki[off:off + chunk] for off in offs]
        pos_chunks = []
        for off in offs:
            pos = torch.arange(chunk)
            pos[4:] += off
            pos_chunks.append(pos)
        t0 = time.time()
        E_list, D_list, idxs_init, rel_err = muse_start_band(
            model, wh, ids_chunks, pos_chunks, full,
            a.r, a.r_layer, a.g, levels=a.levels, device='cuda:0')
        print(f'init rel_err {rel_err:.4f} in {time.time()-t0:.0f}s', flush=True)
        with torch.no_grad():
            for l in full:
                pair.E[l].copy_(E_list[l].to('cuda:0'))
                pair.D[l].copy_(D_list[l].to('cuda:0'))
        torch.save({'E': {str(l): E_list[l].cpu() for l in full},
                    'D': {str(l): D_list[l].cpu() for l in full},
                    'rel_err': rel_err}, init_path)

    with torch.no_grad():
        for l in range(L):
            if l not in full:
                pair.E[l].zero_()
                pair.D[l].zero_()

    opt_state = None
    start_step = 0
    if a.resume and os.path.exists(a.resume):
        print(f'resuming from {a.resume}...', flush=True)
        sd = torch.load(a.resume, map_location='cuda:0', weights_only=False)
        with torch.no_grad():
            for l in range(L):
                pair.E[l].copy_(sd['E'][l])
                pair.D[l].copy_(sd['D'][l])
        if 'm' in sd and 's2' in sd:
            opt_state = {'m': sd['m'], 's2': sd['s2']}
            print('optimizer state restored', flush=True)
        if 'wh' in sd:
            print('whitening embedded in checkpoint — overriding any sidecar', flush=True)
            for l in full:
                for key in ('mu', 'Lk', 'Lv', 'Lik', 'Liv', 'c'):
                    getattr(wh, key)[l] = sd['wh'][key][str(l)].to('cuda:0')
                wh.wk[l], wh.wv[l] = sd['wh']['wk'][str(l)], sd['wh']['wv'][str(l)]

    def wh_state():
        return {key: {str(l): getattr(wh, key)[l].cpu() for l in full}
                for key in ('mu', 'Lk', 'Lv', 'Lik', 'Liv', 'c')} | \
               {'wk': {str(l): wh.wk[l] for l in full},
                'wv': {str(l): wh.wv[l] for l in full}}

    def ckpt_fn(pair, step, opt_state=None):
        sd = {'step': step, 'r': a.r, 'r_layer': a.r_layer, 'g': a.g,
              'levels': a.levels, 'cyclic': True,
              'E': [e.cpu() for e in pair.E], 'D': [d_.cpu() for d_ in pair.D],
              'codec_layers': full, 'wh': wh_state()}
        if opt_state:
            sd.update(opt_state)
        torch.save(sd, a.out)

    print('training...', flush=True)
    src = [wiki, py]
    curve = train_loop(model, pair, wh, idxs, src, a.steps, a.lr, total,
                       device='cuda:0', rep=a.repeat, pos_jump=a.pos_jump,
                       s_pos=a.s_pos, ckpt_fn=ckpt_fn,
                       T=a.seq_len, codec_layers=full, step_fn=muse_train_step,
                       opt_state=opt_state)
    print('TRAIN-DONE', flush=True)


if __name__ == '__main__':
    main()
