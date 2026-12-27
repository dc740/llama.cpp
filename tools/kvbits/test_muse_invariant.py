"""muse adaptation invariant test: with zero codec layers the student pass
must reproduce the teacher exactly -> KL ~ 0. validates the entire muse
reimplementation (sandwich norms, gated attention, qk_norm+scale, NoPE/rope
handling, normed embedding, softcapped KL, sharded-device plumbing) in one shot.

second invariant: hs[-1] from the wrapper must ALREADY be final-normed —
checked by comparing softcapped lm_head logits against the model's own.

usage: python test_muse_invariant.py [--t 512]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('USE_HUB_KERNELS', 'NO')
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t', type=int, default=512)
    ap.add_argument('--model', default='/work/muse-hf' if os.path.exists('/work/muse-hf/config.json') else 'meta-models/Muse-Glimmer-1.5-30B')
    a = ap.parse_args()

    from transformers import MuseGlimmerForConditionalGeneration, AutoTokenizer
    from train_codec import CodecPair, Whitening, band_slices, band_indices, register_fp32mem_attention
    from muse_adapt import (muse_train_step, muse_capture_hidden, muse_logits,
                            muse_lm, muse_text_config)

    register_fp32mem_attention()
    print('loading muse sharded...', flush=True)
    t0 = time.time()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map='auto',
        use_kernels=False).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f'loaded in {time.time()-t0:.0f}s', flush=True)

    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B') if False else AutoTokenizer.from_pretrained(a.model)
    T = a.t
    torch.manual_seed(0)
    ids = torch.randint(1000, 50000, (T,))
    pos = torch.arange(T)

    # invariant 1: wrapper hidden_states[-1] is final-normed — softcapped
    # lm_head of it must reproduce the model's own logits.
    out = model(ids[None].to(next(model.parameters()).device),
                position_ids=pos[None].to(next(model.parameters()).device),
                output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    zref = out.logits[0].float()
    zmine = muse_logits(model, hs[-1][0].to(zref.device))
    d = (zref.cpu() - zmine.cpu()).abs().max().item()
    print(f'logit-reconstruction maxdiff: {d:.6f}', flush=True)
    norm_ok = d < 0.1
    print(f'NORM-INVARIANT: {"OK" if norm_ok else "FAIL"}', flush=True)

    # report layer/devices geometry
    lm = muse_lm(model)
    devs = {}
    for l in range(len(lm.layers)):
        dv = str(next(lm.layers[l].self_attn.q_proj.parameters()).device)
        devs[dv] = devs.get(dv, 0) + 1
    print('layer device distribution:', devs, flush=True)
    full = [i for i, t_ in enumerate(muse_text_config(model).layer_types) if t_ == 'full_attention']
    print('full-attention layers:', full, flush=True)

    # invariant 2: zero-codec student == teacher -> KL ~ 0
    tc = muse_text_config(model)
    L = len(lm.layers)
    H_kv, dhead = tc.num_key_value_heads, tc.head_dim
    wh = Whitening(L, H_kv, dhead, 500000.0, 'cuda:0')
    wh.c = [torch.zeros(2 * H_kv * dhead, device='cuda:0') for _ in range(L)]
    kv_dim = 2 * H_kv * dhead
    pair = CodecPair(L, 512, 512, kv_dim)  # geometry irrelevant — no codec layers
    slices = band_slices(L, 512, 512, 0, cyclic=True)
    idxs = band_indices(slices, torch.device('cuda:0'), r=512)
    loss = muse_train_step(model, pair, wh, idxs, ids, pos, window=128,
                           codec_layers=[], backward=False)
    print(f'zero-codec loss: {loss:.6f}', flush=True)
    ok = loss < 0.01
    print(f'STUDENT-INVARIANT: {"OK" if ok else "FAIL"}', flush=True)
    print('MUSE-INVARIANT-DONE', flush=True)
    sys.exit(0 if (norm_ok and ok) else 1)


if __name__ == '__main__':
    main()
