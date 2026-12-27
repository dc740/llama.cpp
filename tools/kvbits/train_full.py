"""full-scale codec training runner — the phase-1 reproduction driver.
usage: python train_full.py --model Qwen/Qwen3-4B --steps 600 --out /path/ckpt.pt
designed for server GPUs (P40 fp32) but runs anywhere. frame + init are built
once and cached next to the output — reruns skip straight to training.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-4B')
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--total', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seq-len', type=int, default=8192)
    ap.add_argument('--r', type=int, default=4096)
    ap.add_argument('--r-layer', type=int, default=1536)
    ap.add_argument('--g', type=int, default=256)
    ap.add_argument('--levels', type=int, default=16)
    ap.add_argument('--cyclic', action='store_true', default=True)
    ap.add_argument('--pos-jump', action='store_true')
    ap.add_argument('--s-pos', type=int, default=32768)
    ap.add_argument('--repeat', type=int, default=2048)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume', default='')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--attn-dtype', default='auto', choices=['auto', 'fp32', 'bf16'])
    ap.add_argument('--codec-layers', default='', help='comma-separated layer indices to codec; empty=all')
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    total = a.total or a.steps

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_codec import (CodecPair, Whitening, build_frame, start_band,
                             band_slices, band_indices, train_loop, wiki_tokens,
                             python_tokens, held_out)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from train_codec import register_fp32mem_attention
    register_fp32mem_attention()
    dev = a.device
    if a.device == 'cuda':
        from train_codec import configure_attention, probe_attention_dtype
        adt = {'fp32': torch.float32, 'bf16': torch.bfloat16}.get(a.attn_dtype)
        if adt is None:
            adt, backends = probe_attention_dtype(torch.device('cuda'))
            configure_attention(adt, backends)
        else:
            configure_attention(adt)
        print(f'attention io dtype: {adt}', flush=True)
    print(f'loading {a.model}...', flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation='fp32mem').to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    L = cfg.num_hidden_layers
    H_kv = cfg.num_key_value_heads
    d = cfg.head_dim if hasattr(cfg, 'head_dim') else cfg.hidden_size // cfg.num_attention_heads
    theta = float(getattr(cfg, 'rope_theta', 1e6))
    print(f'L={L} H_kv={H_kv} d={d} theta={theta}', flush=True)
    wh = Whitening(L, H_kv, d, theta, dev)

    frame_path = a.out + '.frame.pt'
    init_path = a.out + '.init.pt'
    print('loading data...', flush=True)
    wiki = wiki_tokens(tok)
    py = python_tokens(tok)

    if os.path.exists(frame_path):
        print('loading cached frame...', flush=True)
        sd = torch.load(frame_path, map_location=dev, weights_only=False)
        wh.mu, wh.Lk, wh.Lv = sd['mu'], sd['Lk'], sd['Lv']
        wh.Lik, wh.Liv = sd['Lik'], sd['Liv']
        wh.wk, wh.wv, wh.c = sd['wk'], sd['wv'], sd['c']
    else:
        # frame chunks spanning positions to 32k — 8x2048 instead of oracle's
        # 4x4096: same tokens/positions, half the attention memory (P40 is 24GB)
        chunk = 2048
        S_POS = 32768
        nch = 8
        offs = [round(i * (S_POS - chunk) / (nch - 1)) for i in range(nch)]
        ids_chunks, pos_chunks = [], []
        for ci, off in enumerate(offs):
            ids_chunks.append(wiki[ci * chunk:(ci + 1) * chunk].to(dev))
            pos = torch.arange(chunk, device=dev)
            pos[4:] += off
            pos_chunks.append(pos)
        t0 = time.time()
        build_frame(model, wh, ids_chunks, pos_chunks, sinks=4, device=dev)
        print(f'frame built in {time.time()-t0:.0f}s', flush=True)
        torch.save({'mu': wh.mu, 'Lk': wh.Lk, 'Lv': wh.Lv, 'Lik': wh.Lik,
                    'Liv': wh.Liv, 'wk': wh.wk, 'wv': wh.wv, 'c': wh.c}, frame_path)

    slices = band_slices(L, a.r, a.r_layer, a.g, cyclic=a.cyclic)
    idxs = band_indices(slices, torch.device(dev), r=a.r)
    kv_dim = 2 * H_kv * d
    pair = CodecPair(L, a.r, a.r_layer, kv_dim)
    pair.levels = a.levels

    if a.resume and os.path.exists(a.resume):
        print(f'resuming from {a.resume}...', flush=True)
        sd = torch.load(a.resume, map_location=dev, weights_only=False)
        with torch.no_grad():
            for l in range(L):
                pair.E[l].copy_(sd['E'][l])
                pair.D[l].copy_(sd['D'][l])
        start_step = sd.get('step', 0)
        resume_opt = sd.get('opt')
    elif os.path.exists(init_path):
        print('loading cached init...', flush=True)
        sd = torch.load(init_path, map_location=dev, weights_only=False)
        with torch.no_grad():
            for l in range(L):
                pair.E[l].copy_(sd['E'][l])
                pair.D[l].copy_(sd['D'][l])
        start_step = 0
    else:
        print('start_band init (8x2048 spanning 32k)...', flush=True)
        chunk = 2048
        S_POS = 32768
        nch = 8
        offs = [round(i * (S_POS - chunk) / (nch - 1)) for i in range(nch)]
        ids_chunks, pos_chunks = [], []
        for ci, off in enumerate(offs):
            ids_chunks.append(wiki[ci * chunk:(ci + 1) * chunk].to(dev))
            pos = torch.arange(chunk, device=dev)
            pos[4:] += off
            pos_chunks.append(pos)
        t0 = time.time()
        E_list, D_list, idxs, rel_err = start_band(
            model, wh, ids_chunks, pos_chunks,
            r=a.r, r_layer=a.r_layer, g=a.g, levels=a.levels,
            cyclic=a.cyclic, sinks=4, device=dev)
        print(f'init rel_err {rel_err:.4f} in {time.time()-t0:.0f}s', flush=True)
        with torch.no_grad():
            for l in range(L):
                pair.E[l].copy_(E_list[l])
                pair.D[l].copy_(D_list[l])
        torch.save({'E': [e.cpu() for e in E_list], 'D': [dd.cpu() for dd in D_list]},
                   init_path)
        start_step = 0

    codec_layers = None
    if a.codec_layers:
        codec_layers = [int(x) for x in a.codec_layers.split(',')]
        print(f'codec layers subset: {len(codec_layers)} of {L}', flush=True)
    resume_opt = locals().get('resume_opt')
    for l in range(L):
        pair.E[l] = torch.nn.Parameter(pair.E[l].to(dev))
        pair.D[l] = torch.nn.Parameter(pair.D[l].to(dev))
    pair.E = torch.nn.ParameterList(pair.E)
    pair.D = torch.nn.ParameterList(pair.D)

    src = [wiki, py]
    step0 = {'step': start_step, **held_out(model, pair, wh, idxs, src, device=dev, T_eval=2048, n=4, n_rep=2, codec_layers=codec_layers)}
    print('initial held_out:', step0, flush=True)

    def log_fn(d):
        print({'time': round(time.time()), **d}, flush=True)

    def ckpt_fn(pair, step, opt_state=None):
        sd = {'E': [p.detach().cpu() for p in pair.E],
              'D': [p.detach().cpu() for p in pair.D], 'step': step,
              'lr': a.lr, 'r': a.r, 'r_layer': a.r_layer, 'g': a.g,
              'levels': a.levels, 'cyclic': a.cyclic}
        if opt_state:
            sd['opt'] = opt_state
        torch.save(sd, a.out)

    t0 = time.time()
    curve = train_loop(model, pair, wh, idxs, src, steps=a.steps, lr=a.lr,
                       total=total, device=dev, pos_jump=a.pos_jump,
                       rep=a.repeat, log_fn=log_fn, ckpt_fn=ckpt_fn, T=a.seq_len, s_pos=a.s_pos,
                       opt_state=resume_opt if a.resume else None,
                       codec_layers=codec_layers)
    print(f'training done in {(time.time()-t0)/3600:.1f}h', flush=True)
    final = {'step': a.steps, **held_out(model, pair, wh, idxs, src, device=dev, codec_layers=codec_layers)}  # full T=8192 eval at end
    print('final held_out:', final, flush=True)
    ckpt_fn(pair, a.steps)
    print('TRAIN-DONE', flush=True)


if __name__ == '__main__':
    main()
