"""muse-glimmer adaptation layer for codec training.

muse differs from qwen3 in every attention detail that matters:
- sandwich normalization (post-norm inside both residuals, 4 norms/layer)
- gated attention output: o = o * sigmoid(gate_proj(normed_input))
- shared scale-free qk RMSNorm pre-rope; q additionally scaled by qk_scale_factor
- per-layer rope: full-attention layers are NoPE (layer_rope_theta[i] == 0),
  sliding layers use rope theta 500000. codec targets ONLY the NoPE full layers,
  so the whitening rope-mean correction vanishes for codec layers.
- normed embedding; final softcap logits: T * tanh(lm_head(h) * mult / T)

the student pass here replicates the teacher's exact math; the zero-codec
invariant (loss ~ 0 with codec_layers=[]) is the acceptance test.
"""
import torch
import torch.nn.functional as F

from train_codec import ATTN_BACKENDS, ATTN_DTYPE


def muse_lm(model):
    """text tower of the multimodal wrapper."""
    return model.model.language_model


def muse_text_config(model):
    return model.config.text_config


def layer_uses_rope(model, l):
    lrt = muse_text_config(model).layer_rope_theta
    return bool(lrt[l])


def attn_sdpa(qh4, kh4, vh4, scale):
    """platform-probed sdpa, same contract as qwen path."""
    adt = ATTN_DTYPE
    if qh4.is_cuda and ATTN_BACKENDS:
        from torch.nn.attention import sdpa_kernel
        try:
            with sdpa_kernel(ATTN_BACKENDS):
                return F.scaled_dot_product_attention(
                    qh4.to(adt), kh4.to(adt), vh4.to(adt), is_causal=True, scale=scale)
        except RuntimeError:
            pass
    return F.scaled_dot_product_attention(
        qh4.to(adt), kh4.to(adt), vh4.to(adt), is_causal=True, scale=scale)


def muse_qk_rope(model, l, attn, x, pos):
    """project q/k/v from input_layernorm-ed x, apply qk_norm/scale/rope exactly
    as the muse attention module. returns q [T,H_q,d], k,v [T,H_kv,d] post-rope."""
    lm = muse_lm(model)
    tc = muse_text_config(model)
    H_q, H_kv, d = tc.num_attention_heads, tc.num_key_value_heads, attn.head_dim
    q = attn.q_proj(x).view(-1, H_q, d)
    k = attn.k_proj(x).view(-1, H_kv, d)
    v = attn.v_proj(x).view(-1, H_kv, d)
    # shared scale-free norm over head_dim; q gets the extra scale factor.
    # model applies these to [B,H,T,d]; norm is over last dim so layout-free.
    q = attn.qk_norm(q) * attn.qk_scale_factor
    k = attn.qk_norm(k)
    if layer_uses_rope(model, l):
        cos, sin = lm.rotary_emb(x[None].float(), pos[None].to(x.device))
        # rotary module may live on a different shard device than the layer
        cos, sin = cos.to(device=x.device, dtype=x.dtype), sin.to(device=x.device, dtype=x.dtype)
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            apply_rotary_pos_emb)
        qh = q.transpose(0, 1)[None]
        kh = k.transpose(0, 1)[None]
        q, k = apply_rotary_pos_emb(qh, kh, cos, sin)
        q = q[0].transpose(0, 1)
        k = k[0].transpose(0, 1)
    return q, k, v


def muse_kv_from_hidden(model, l, x, pos):
    """exact post-rope k/v of layer l from pre-input_layernorm hidden x [T, embd].
    for NoPE codec layers this is rope-free — whitening needs no rope-mean term."""
    layer = muse_lm(model).layers[l]
    xn = layer.input_layernorm(x)
    _, k, v = muse_qk_rope(model, l, layer.self_attn, xn, pos)
    return k.detach(), v.detach()


def muse_student_attention(model, l, x, pos, k_dec, v_dec, T,
                           sinks=4, window=128):
    """one muse layer's attention with coded-region k/v replaced by decoded codes.
    replicates gated output exactly. exact paths detached; grads flow only
    through k_dec/v_dec."""
    layer = muse_lm(model).layers[l]
    xn = layer.input_layernorm(x)
    attn = layer.self_attn
    tc = muse_text_config(model)
    H_q, H_kv = tc.num_attention_heads, tc.num_key_value_heads
    q, k_ex, v_ex = muse_qk_rope(model, l, attn, xn, pos)
    k_ex = k_ex.detach()
    v_ex = v_ex.detach()
    lo, hi = sinks, max(sinks, T - window)
    k_mix = torch.cat([k_ex[:lo], k_dec[lo:hi], k_ex[hi:]], 0)
    v_mix = torch.cat([v_ex[:lo], v_dec[lo:hi], v_ex[hi:]], 0)
    qh4 = q.transpose(0, 1)[None]
    kh4 = k_mix.transpose(0, 1)[None]
    vh4 = v_mix.transpose(0, 1)[None]
    rep = H_q // H_kv
    kh4 = kh4.repeat_interleave(rep, 1)
    vh4 = vh4.repeat_interleave(rep, 1)
    o = attn_sdpa(qh4, kh4, vh4, attn.scaling)
    o = o[0].transpose(0, 1).reshape(T, -1)
    # gated output — gate input is the SAME normed hidden fed to q/k/v
    o = o * torch.sigmoid(attn.gate_proj(xn))
    return attn.o_proj(o.to(attn.o_proj.weight.dtype))


def muse_layer_forward(model, l, x, pos, kd, vd, T, sinks=4, window=128):
    """full muse decoder layer, sandwich-norm structure exactly as the module."""
    layer = muse_lm(model).layers[l]
    a = muse_student_attention(model, l, x, pos, kd, vd, T, sinks, window)
    a = layer.post_attention_layernorm(a)
    x = x + a
    xn = layer.pre_feedforward_layernorm(x)
    m = layer.mlp(xn)
    m = layer.post_feedforward_layernorm(m)
    return x + m


def _dev_of(module):
    return next(module.parameters()).device


def muse_student_hidden(model, ids, pos, kds, vds, train=True):
    """full student forward across possibly-sharded layers.
    x hops devices with the layer that owns it; kds/vds must be moved by caller
    to the layer's device. returns final normed hidden [T, embd]."""
    from torch.utils.checkpoint import checkpoint
    lm = muse_lm(model)
    x = lm.embed_tokens(ids.to(_dev_of(lm.embed_tokens)))
    T = ids.shape[0]

    def layer_fn(x, kd, vd, l):
        return muse_layer_forward(model, l, x, pos, kd, vd, T)

    for l in range(len(lm.layers)):
        ldev = _dev_of(lm.layers[l].self_attn.q_proj)
        x = x.to(ldev)
        kd = kds[l].to(ldev)
        vd = vds[l].to(ldev)
        if train:
            x = checkpoint(layer_fn, x, kd, vd, l, use_reentrant=False)
        else:
            x = layer_fn(x, kd, vd, l)
    x = x.to(_dev_of(lm.norm))
    return lm.norm(x)


def muse_logits(model, h):
    """softcapped output logits exactly as the wrapper computes them:
    T * tanh(lm_head(h) * output_multiplier / T)."""
    tc = muse_text_config(model)
    z = model.lm_head(h).float()
    z = z * tc.output_multiplier
    cap = tc.final_logit_softcapping
    return cap * torch.tanh(z / cap)


def muse_capture_hidden(model, ids, pos):
    """teacher pass through the multimodal wrapper, text-only.
    returns per-layer attention-input hidden states + final normed hidden.
    VERIFY: transformers 5.x hs[-1] already final-normed (same as qwen)."""
    out = model(ids[None].to(next(model.parameters()).device),
                position_ids=pos[None].to(next(model.parameters()).device),
                output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    return [h[0] for h in hs[:-1]], hs[-1][0]


def muse_kl_grad(model, ht, hs, window, chunk=64):
    """KL(teacher||student) past window + grad wrt student hidden, through the
    softcapped logit path — memory-careful: muse vocab x hidden fp32 is 7GB,
    so the weight is NEVER copied to fp32; chunk hiddens travel to the weight's
    device instead. chunkwise, zero graph retention."""
    n = len(hs) - window
    g = torch.zeros(len(hs) - window, hs.shape[1], device=hs.device, dtype=torch.float32)
    total = 0.0
    tc = muse_text_config(model)
    cap, mult = tc.final_logit_softcapping, tc.output_multiplier
    W = model.lm_head.weight          # [vocab, hidden] bf16, stays in place
    wdev = W.device
    with torch.no_grad():
        for i in range(window, len(hs), chunk):
            ht_c = ht[i:i + chunk].to(wdev).to(W.dtype)
            hs_c = hs[i:i + chunk].to(wdev).to(W.dtype)
            # matmul in weight dtype (fp32 accumulation internally), upcast output
            zt = torch.nn.functional.linear(ht_c, W).float() * mult
            zs = torch.nn.functional.linear(hs_c, W).float() * mult
            zt = cap * torch.tanh_(zt.div_(cap))
            zs = cap * torch.tanh_(zs.div_(cap))
            lt = zt.log_softmax(-1)
            ls = zs.log_softmax(-1)
            pt = lt.exp()
            total += float((pt * (lt - ls)).sum()) / n
            # d KL/d z_s rows = (p_s - p_t)/n; chain through softcap+scale into du,
            # then du @ W into hidden space — all without a fp32 weight copy
            ps = ls.exp()
            dp = (ps - pt).div_(n)
            del lt, ls, pt, ps
            # softcap backprop factor: dz/du = 1 - tanh^2 = 1 - (z/cap)^2
            tanh_u = zs.div_(cap)     # zs now holds tanh(u/cap); reuse buffer
            du = dp.mul_(1.0 - tanh_u.pow_(2)).mul_(mult)
            del tanh_u, zt, zs
            gchunk = torch.nn.functional.linear(du.to(W.dtype), W.t()).float()                 if False else (du.to(W.dtype) @ W).float()
            g[i - window:i - window + du.shape[0]] = gchunk.to(g.device)
            del dp, du, gchunk, ht_c, hs_c
    return total, g


def muse_train_step(model, pair, wh, idxs, ids, pos, window=128,
                    codec_layers=None, backward=True, sinks=4, cdev=None):
    """muse mirror of train_step. codec machinery centralized on cdev;
    layer hiddens hop there for encode and back for the student pass.
    whitening is rope-free: muse codec layers are NoPE."""
    if cdev is None:
        cdev = pair.E[0].device
    T = ids.shape[0]
    L = len(pair.E)
    use_codec = [True] * L if codec_layers is None else [l in codec_layers for l in range(L)]
    xs, ht = muse_capture_hidden(model, ids, pos)
    exact_kv = []
    ys = {}
    for l in range(L):
        k, v = muse_kv_from_hidden(model, l, xs[l], pos.to(xs[l].device))
        exact_kv.append((k, v))
        if use_codec[l]:
            y = layer_target_gpu(k, v, pos, wh, l)
            ys[l] = (y - (wh.c[l].to(y.device) if wh.c is not None else 0)).to(cdev)
    h = muse_encode(pair, ys, idxs, T, cdev)
    zb = pair.round_ste(h).bfloat16().float()
    kds, vds = [], []
    for l in range(L):
        if use_codec[l]:
            k, v = muse_whiten_decode(l, zb, pair, idxs, wh, pos)
        else:
            k, v = exact_kv[l]
        kds.append(k)
        vds.append(v)
    hs = muse_student_hidden(model, ids, pos, kds, vds)
    loss_val, g = muse_kl_grad(model, ht.to(hs.device), hs, window)
    if backward:
        gfull = torch.cat([torch.zeros(window, g.shape[1], device=g.device), g], 0).to(hs.dtype)
        hs.backward(gfull)
    return loss_val


def layer_target_gpu(k, v, pos, wh, l):
    """rope-free layer target (muse codec layers are NoPE)."""
    from train_codec import layer_target
    return layer_target(k, v, pos.to(k.device), wh.mu[l].to(k.device),
                        wh.Lk[l].to(k.device), wh.Lv[l].to(k.device),
                        wh.wk[l], wh.wv[l], wh.theta, wh.d, use_rope=False)


def muse_whiten_decode(l, zb, pair, idxs, wh, pos):
    """rope-free decode."""
    from train_codec import whiten_decode
    return whiten_decode(l, zb, pair, idxs, wh, pos.to(zb.device), use_rope=False)


def muse_encode(pair, ys_by_layer, idxs, T, cdev):
    """shared superposition code from ONLY the codec layers contributions.
    dead layers never encode — the code capacity belongs to codec layers alone."""
    h = torch.zeros(T, pair.r, device=cdev, dtype=torch.float32)
    for l, y in ys_by_layer.items():
        h.index_add_(1, idxs[l].to(cdev), y @ pair.E[l].to(cdev))
    return h


@torch.no_grad()
def muse_calibrate_whitening(model, wh, ids_list, codec_layers):
    """mu (per-head mean keys) + c (target column means) over calibration
    sequences, CODEC LAYERS ONLY — sliding layers never enter the codec.
    rope-free: muse codec layers are NoPE so mu is the plain mean key."""
    from train_codec import layer_target
    use = sorted(codec_layers)
    ksum = {l: torch.zeros(wh.H, wh.d) for l in use}
    cnt = 0
    for ids in ids_list:
        T = len(ids)
        pos = torch.arange(T)
        xs, _ = muse_capture_hidden(model, ids, pos)
        for l in use:
            k, v = muse_kv_from_hidden(model, l, xs[l], pos)
            ksum[l] += k.float().sum(0).cpu()
        cnt += T
    for l in use:
        wh.mu[l] = (ksum[l] / cnt).cuda() if torch.cuda.is_available() else (ksum[l] / cnt)
    tsum = {l: None for l in use}
    cnt = 0
    for ids in ids_list:
        T = len(ids)
        pos = torch.arange(T)
        xs, _ = muse_capture_hidden(model, ids, pos)
        for l in use:
            k, v = muse_kv_from_hidden(model, l, xs[l], pos)
            y = layer_target(k, v, pos.to(k.device), wh.mu[l].to(k.device),
                             wh.Lk[l].to(k.device), wh.Lv[l].to(k.device),
                             wh.wk[l], wh.wv[l], wh.theta, wh.d, use_rope=False)
            tsum[l] = y.sum(0).cpu() if tsum[l] is None else tsum[l] + y.sum(0).cpu()
        cnt += T
    if wh.c is None:
        wh.c = [None] * wh.L
    for l in use:
        wh.c[l] = (tsum[l] / cnt).to(wh.mu[l].device)
    return wh


@torch.no_grad()
def muse_start_band(model, wh, ids_chunks, pos_chunks, codec_layers,
                    r, r_layer, g, levels=16, sinks=4, device='cpu'):
    """residual-PCA init for muse: collect rope-free whitened targets over
    codec layers only, then the shared core. returns (E_list, D_list, idxs, rel_err)."""
    from train_codec import start_band_from_targets, layer_target
    L = wh.L
    Y0 = [[] for _ in range(L)]
    for ids, pos in zip(ids_chunks, pos_chunks):
        xs, _ = muse_capture_hidden(model, ids, pos)
        for l in codec_layers:
            k, v = muse_kv_from_hidden(model, l, xs[l], pos)
            y = layer_target(k, v, pos.to(k.device), wh.mu[l].to(k.device),
                             wh.Lk[l].to(k.device), wh.Lv[l].to(k.device),
                             wh.wk[l], wh.wv[l], wh.theta, wh.d, use_rope=False)
            y = y - wh.c[l].to(y.device)[None, :]
            Y0[l].append(y[sinks:].half().cpu())
    for l in codec_layers:
        Y0[l] = torch.cat(Y0[l], 0).to(device)
    return start_band_from_targets(Y0, L, wh.H, wh.d, r, r_layer, g, levels,
                                   cyclic=True, sinks=sinks, device=device,
                                   active=codec_layers)


@torch.no_grad()
def muse_loss_only(model, pair, wh, idxs, ids, pos, window=128, start=0,
                   codec_layers=None):
    """muse mirror of loss_only: no-grad student KL + at_limit fraction."""
    from train_codec import quantize_odd
    T = ids.shape[0]
    L = len(pair.E)
    use_codec = [True] * L if codec_layers is None else [l in codec_layers for l in range(L)]
    cdev = pair.E[0].device
    xs, ht = muse_capture_hidden(model, ids, pos)
    exact_kv = []
    ys = {}
    for l in range(L):
        k, v = muse_kv_from_hidden(model, l, xs[l], pos.to(xs[l].device))
        exact_kv.append((k, v))
        if use_codec[l]:
            y = layer_target_gpu(k, v, pos, wh, l)
            ys[l] = (y - (wh.c[l].to(y.device) if wh.c is not None else 0)).to(cdev)
    h = muse_encode(pair, ys, idxs, T, cdev)
    z = quantize_odd(h, pair.levels)
    at_limit = float((z.abs() == pair.levels - 1).float().mean())
    kds, vds = [], []
    for l in range(L):
        if use_codec[l]:
            k, v = muse_whiten_decode(l, z.bfloat16().float(), pair, idxs, wh, pos)
        else:
            k, v = exact_kv[l]
        kds.append(k)
        vds.append(v)
    hs = muse_student_hidden(model, ids, pos, kds, vds, train=False)
    lo = max(window, start)
    n = len(hs) - lo
    htd = ht.to(hs.device)
    tot = 0.0
    chunk = 64
    for i in range(lo, len(hs), chunk):
        zt = muse_logits(model, htd[i:i + chunk])
        zs = muse_logits(model, hs[i:i + chunk])
        tot += float((zt.softmax(-1) * (zt.log_softmax(-1) - zs.log_softmax(-1))).sum()) / n
    return tot, at_limit


def muse_value_metric(model, l):
    """per-kv-head value metric through o_proj geometry — same construction as
    qwen, muse paths. the input-dependent gate is a scalar per-position effect,
    absorbed in per-block scales rather than the metric."""
    attn = muse_lm(model).layers[l].self_attn
    tc = muse_text_config(model)
    H_q, H_kv, d = tc.num_attention_heads, tc.num_key_value_heads, attn.head_dim
    G = H_q // H_kv
    W = attn.o_proj.weight.float().cpu()
    blocks = W.view(W.shape[0], H_kv, G, d)
    A = torch.einsum('ohgd,ohge->hde', blocks, blocks)
    return A * d / A.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]


@torch.no_grad()
def muse_build_frame(model, wh, ids_chunks, pos_chunks, codec_layers,
                     sinks=4, device='cpu'):
    """the full whitening frame for muse, codec layers only, rope-free:
    query-metric key whitening (E[qq^T] of exact attention queries — post
    qk_norm/scale, NoPE so no rotation anywhere), o_proj value metric,
    mean keys, per-block scales, column means. fills wh in place."""
    from train_codec import sqrt_metric, layer_target
    lm = muse_lm(model)
    tc = muse_text_config(model)
    H, d = wh.H, wh.d
    g_q = tc.num_attention_heads // H
    use = sorted(codec_layers)
    Sq = {l: torch.zeros(H, d, d, dtype=torch.float64) for l in use}
    K_all = {l: [] for l in use}
    V_all = {l: [] for l in use}
    for ids, pos in zip(ids_chunks, pos_chunks):
        xs, _ = muse_capture_hidden(model, ids, pos)
        for l in use:
            layer = lm.layers[l]
            xn = layer.input_layernorm(xs[l])
            q, k, v = muse_qk_rope(model, l, layer.self_attn, xn, pos.to(xn.device))
            T = xn.shape[0]
            qf = q.view(T, -1, g_q, d)  # [T, H_kv, g, d] — grouped like qwen
            # NOTE: muse head order is contiguous q heads; group g heads per kv head
            qf = qf[sinks:].float()
            Sq[l] += torch.einsum('nhgd,nhge->hde', qf.double().cpu(), qf.double().cpu())
            K_all[l].append(k[sinks:].float().cpu())
            V_all[l].append(v[sinks:].float().cpu())
    n_tot = sum(len(x) for x in K_all[use[0]])
    wk_list, wv_list = {}, {}
    c_list = {}
    for l in use:
        kl = torch.cat(K_all[l], 0).reshape(-1, H, d)
        vl = torch.cat(V_all[l], 0).reshape(-1, H, d)
        # NoPE: plain mean, no de-rotation
        mu = kl.mean(0)
        wh.mu[l] = mu.to(device)
        Ak = (Sq[l] / (n_tot * g_q)).float()
        Av = muse_value_metric(model, l)
        Lk = [sqrt_metric(Ak[h]) for h in range(H)]
        Lv = [sqrt_metric(Av[h]) for h in range(H)]
        wh.Lk[l] = torch.stack([x[0] for x in Lk]).to(device)
        wh.Lv[l] = torch.stack([x[0] for x in Lv]).to(device)
        wh.Lik[l] = torch.stack([x[1] for x in Lk]).to(device)
        wh.Liv[l] = torch.stack([x[1] for x in Lv]).to(device)
        kk = kl.permute(1, 0, 2)  # [H, n, d]
        k0 = kk - mu[:, None, :]
        yk = torch.einsum('hnd,hde->hne', k0, wh.Lk[l].cpu()).permute(1, 0, 2).reshape(n_tot, -1)
        vv = vl.permute(1, 0, 2)
        yv = torch.einsum('hnd,hde->hne', vv, wh.Lv[l].cpu()).permute(1, 0, 2).reshape(n_tot, -1)
        wk = float(1.0 / (yk - yk.mean(0)).pow(2).sum(1).mean().sqrt())
        wv = float(1.0 / (yv - yv.mean(0)).pow(2).sum(1).mean().sqrt())
        wh.wk[l] = wk
        wh.wv[l] = wv
        c_list[l] = torch.cat([yk.mean(0) * wk, yv.mean(0) * wv])
        del kl, vl, kk, k0, yk, vv, yv
    if wh.c is None or len(wh.c) != wh.L:
        wh.c = [torch.zeros(2 * H * d, device=device) for _ in range(wh.L)]
    for l in use:
        wh.c[l] = c_list[l].to(device)
    return wh
