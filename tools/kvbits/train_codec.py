"""train_codec.py — clean-room implementation of TRAINING-SPEC.md.

Phase 1 of the KVBits integration. Never imports oracle code; validated
numerically against the published artifact + frozen captures.

Structure mirrors the spec: band layout / whitening / encode / decode /
training step / data / positions. PyTorch, single-GPU.
"""
import torch

# ---------------------------------------------------------------- band layout
def band_slices(L: int, r: int, r_layer: int, g: int, cyclic: bool):
    """Per-layer band (g, start, b): global bytes [0,g) shared by all layers,
    local [start_l, start_l+b) cyclically wrapping within the region after g.
    64-aligned per spec. Returns list of (g, start, b) in VARIABLE units
    (bytes-of-pairs; the packed-byte width is r/2)."""
    if r_layer >= r:
        return [(r, r, 0)] * L
    b = r_layer - g
    local_len = r - g
    span = local_len - b
    assert g % 64 == 0 and b % 64 == 0 and span >= 0
    out = []
    for l in range(L):
        if cyclic and span > 0:
            start = g + (l * 64) % (span + 64)  # stride-64 cyclic placement
        else:
            start = g + min(l * 64, span) if span else g
        out.append((g, start, b))
    return out

def scatter_index(g: int, start: int, b: int, r: int):
    """The variable indices of one layer's band within the shared r-wide code:
    global [0,g) then local [start, start+b) wrapping mod (r-g) region."""
    idx = list(range(g))
    for i in range(b):
        idx.append(g + (start - g + i) % (r - g))
    return torch.tensor(idx, dtype=torch.long)

# ------------------------------------------------------------------- whitening
@torch.no_grad()
def capture_whitening(model, layer_hooks, tokens, device):
    """One exact-cache pass over calibration tokens; collect per-(layer,head)
    mean and scale of post-RoPE keys and values. layer_hooks: functions that
    capture (k, v) per layer — implementation depends on model integration.
    Returns dict per layer: mu_k, mu_v [H_kv, d], scale stats."""
    raise NotImplementedError("model-integration specific — filled per backbone")

# ------------------------------------------------------------- encode/decode
class CodecPair(torch.nn.Module):
    """The trainable pair: E encodes whitened kv into shared code space,
    D decodes a layer's band back to kv. Shapes per TRAINING-SPEC."""
    def __init__(self, L: int, r: int, r_layer: int, kv_dim: int, levels: int = 16):
        super().__init__()
        self.L, self.r, self.r_layer, self.levels = L, r, r_layer, levels
        self.E = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(kv_dim, r_layer)) for _ in range(L)])
        self.D = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(r_layer, kv_dim)) for _ in range(L)])

    def init_from_W(self, W: torch.Tensor, idxs: list[torch.Tensor]):
        """D_l = W rows of the layer band; E_l = pseudo-inverse of that slice.
        W: [r, kv_dim] the frozen shared projection (from whitening/W-shared)."""
        with torch.no_grad():
            for l in range(self.L):
                wl = W[idxs[l]]                      # [r_layer, kv_dim]
                self.D[l].copy_(wl)
                self.E[l].copy_(torch.linalg.pinv(wl))  # [kv_dim, r_layer]

    @staticmethod
    def round_ste(h: torch.Tensor, levels: int = 16):
        """round to the 16 odd levels {-15..15} with straight-through gradient:
        nearest odd = clamp(round((x+1)/2)*2-1). forward uses z, grad of h passes."""
        top = levels - 1  # 15
        z = (2 * torch.round((h + top) / 2) - top).clamp(-top, top)
        return h + (z - h).detach()

    def encode(self, ys: list[torch.Tensor], idxs: list[torch.Tensor]) -> torch.Tensor:
        """whitened kv per layer [T, kv_dim] -> shared h [T, r] superposition."""
        T = ys[0].shape[0]
        h = torch.zeros(T, self.r, device=ys[0].device, dtype=torch.float32)
        for l in range(self.L):
            h.index_add_(1, idxs[l].to(ys[l].device), ys[l] @ self.E[l])
        return h

    def decode(self, l: int, zb: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """layer l reads its band of the (rounded) shared code back to kv."""
        return zb[:, idx.to(zb.device)] @ self.D[l]


# --------------------------------------------------------- position curriculum
SINKS, WINDOW = 4, 128

def positions(T: int, S_POS: int, rng, device, jump: bool = False) -> torch.Tensor:
    """per spec: tokens at random offsets within [0, S_POS); half contiguous,
    half with a gap jump so long-range positions are trained at 8k lengths."""
    p = torch.arange(T, device=device)
    if not jump:
        p[SINKS:] += int(rng.integers(0, s_pos - T + 1))
        return p
    if rng.random() < 0.5:
        gap = int(rng.integers(0, max(1, S_POS - T)))
        half = T // 2
        p[half:] += gap
    else:
        p[SINKS:] += int(rng.integers(0, S_POS - T + 1))
    return p.clamp(max=S_POS - 1)

# ---------------------------------------------------------------- data pipeline
def python_tokens(tok, n: int, lib_root: str, cache_path: str,
                  max_per_file: int = 4096) -> torch.Tensor:
    """python source files under lib_root, deduped by content hash, in
    path-hash order for determinism. Per TRAINING-SPEC data section."""
    import glob, hashlib, os
    import numpy as np
    if os.path.exists(cache_path):
        return torch.from_numpy(np.load(cache_path).astype(np.int64))
    files = sorted(glob.glob(os.path.join(lib_root, "**", "*.py"), recursive=True),
                   key=lambda f: hashlib.sha1(os.path.relpath(f, lib_root).encode()).hexdigest())
    ids, seen = [], set()
    for f in files:
        try:
            t = open(f, errors="ignore").read()
        except OSError:
            continue
        key = hashlib.sha1(t.encode(errors="ignore")).hexdigest()
        if len(t) < 500 or key in seen:
            continue
        seen.add(key)
        ids += tok(t[:40_000])["input_ids"][:max_per_file]
        if len(ids) >= n:
            break
    arr = np.array(ids[:n], dtype=np.int32)
    np.save(cache_path, arr)
    return torch.from_numpy(arr.astype(np.int64))

def sample_batch(tokens: torch.Tensor, T: int, rng) -> torch.Tensor:
    """random contiguous window of T tokens from the corpus."""
    hi = len(tokens) - T - 1
    start = int(rng.integers(0, max(1, hi)))
    return tokens[start:start + T][None]


# --------------------------------------------------------- model integration
# Teacher capture: hidden states between layers are captured once; per-layer
# post-rope k/v recomputed offline from module weights — zero attention surgery.
# Student pass: per-layer custom attention replacing coded-region k/v with
# decoded codes, exact elsewhere (fixed split per TRAINING-SPEC: the oracle's
# own training-time approximation of sliding-window inference).

import torch.nn.functional as F

@torch.no_grad()
def capture_hidden(model, ids: torch.Tensor, pos: torch.Tensor) -> tuple:
    """one exact pass; returns (per-layer attention-input hidden states,
    final hidden states after norm). Uses output_hidden_states."""
    out = model(ids[None], position_ids=pos[None], output_hidden_states=True,
                use_cache=False)
    hs = out.hidden_states  # tuple[L+1]; hs[0]=embed, hs[l]=after layer l.
    # transformers 5.x: hs[-1] is ALREADY final-normed (verified: lm_head(hs[-1])
    # reproduces out.logits exactly). Applying norm again corrupts the teacher.
    return [h[0] for h in hs[:-1]], hs[-1][0]

def qwen3_kv_from_hidden(model, l: int, x: torch.Tensor, pos: torch.Tensor):
    """recompute post-rope k/v of layer l from its attention input x [T, n_embd]
    (pre-input_layernorm hidden state). Returns k, v as [T, H_kv, d]."""
    layer = model.model.layers[l]
    x = layer.input_layernorm(x)
    attn = layer.self_attn
    H_kv = attn.config.num_key_value_heads
    d = attn.head_dim
    k = attn.k_proj(x).view(-1, H_kv, d)
    v = attn.v_proj(x).view(-1, H_kv, d)
    k = attn.k_norm(k)
    # rope: transformers apply_rotary_pos_emb expects [batch, heads, seq, dim]
    cos, sin = model.model.rotary_emb(x[None], pos[None])
    kh = k.transpose(0, 1)[None]  # [1, H_kv, T, d]
    from transformers.models.qwen3 import modeling_qwen3 as mq
    k, _ = mq.apply_rotary_pos_emb(kh, kh, cos, sin)
    return k[0].transpose(0, 1), v  # [T, H_kv, d] each

def student_attention(model, l: int, x: torch.Tensor, pos: torch.Tensor,
                      k_dec: torch.Tensor, v_dec: torch.Tensor,
                      T: int, sinks: int = SINKS, window: int = WINDOW):
    """one layer's attention with coded-region k/v replaced by decoded codes.
    x [T, n_embd]; k_dec/v_dec [T, H_kv, d] decoded values for ALL positions
    (only the coded region rows are used). Exact paths are detached."""
    layer = model.model.layers[l]
    x = layer.input_layernorm(x)
    attn = layer.self_attn
    H_q = attn.config.num_attention_heads
    H_kv = attn.config.num_key_value_heads
    d = attn.head_dim
    q = attn.q_norm(attn.q_proj(x).view(-1, H_q, d))
    k_ex = attn.k_norm(attn.k_proj(x).view(-1, H_kv, d)).detach()
    v_ex = attn.v_proj(x).view(-1, H_kv, d).detach()
    cos, sin = model.model.rotary_emb(x[None], pos[None])
    from transformers.models.qwen3 import modeling_qwen3 as mq
    qh = q.transpose(0, 1)[None]
    kh = k_ex.transpose(0, 1)[None]
    q, k_ex = mq.apply_rotary_pos_emb(qh, kh, cos, sin)
    q = q[0].transpose(0, 1)          # [T, H_q, d]
    k_ex = k_ex[0].transpose(0, 1)    # [T, H_kv, d] post-rope exact
    # mixed k/v: positions [sinks, T-window) use decoded, edges exact
    lo, hi = sinks, max(sinks, T - window)
    k_mix = torch.cat([k_ex[:lo], k_dec[lo:hi], k_ex[hi:]], 0)
    v_mix = torch.cat([v_ex[:lo], v_dec[lo:hi], v_ex[hi:]], 0)
    # causal SDPA with gqa expansion
    qh4 = q.transpose(0, 1)[None]     # [1, H_q, T, d]
    kh4 = k_mix.transpose(0, 1)[None]
    vh4 = v_mix.transpose(0, 1)[None]
    rep = H_q // H_kv
    kh4 = kh4.repeat_interleave(rep, 1)
    vh4 = vh4.repeat_interleave(rep, 1)
    # attention io dtype is platform-dependent: Pascal sm61 needs fp32 to unlock
    # the mem-efficient kernel (bf16 falls to math backend, materializing
    # [H,T,T] fp32 — fatal at scale); ROCm/RDNA runs bf16 natively at half
    # the memory with tensor cores. ATTN_DTYPE set by configure_attention().
    adt = ATTN_DTYPE
    if qh4.is_cuda and ATTN_BACKENDS:
        from torch.nn.attention import sdpa_kernel
        try:
            with sdpa_kernel(ATTN_BACKENDS):
                o = F.scaled_dot_product_attention(qh4.to(adt), kh4.to(adt), vh4.to(adt), is_causal=True,
                                                   scale=attn.scaling if hasattr(attn, 'scaling') else None)
        except RuntimeError:
            o = F.scaled_dot_product_attention(qh4.to(adt), kh4.to(adt), vh4.to(adt), is_causal=True,
                                               scale=attn.scaling if hasattr(attn, 'scaling') else None)
    else:
        o = F.scaled_dot_product_attention(qh4.to(adt), kh4.to(adt), vh4.to(adt), is_causal=True,
                                           scale=attn.scaling if hasattr(attn, 'scaling') else None)
    o = o[0].transpose(0, 1).reshape(T, -1).to(attn.o_proj.weight.dtype)
    return attn.o_proj(o)


def student_hidden(model, ids: torch.Tensor, pos: torch.Tensor,
                   kds: list, vds: list, train: bool = True) -> torch.Tensor:
    """full student forward: all layers, attention via student_attention with
    per-layer decoded codes, MLPs standard. Returns final normed hidden [T, embd].
    kds/vds: per-layer decoded k/v [T, H_kv, d] (grad-carrying)."""
    from torch.utils.checkpoint import checkpoint
    m = model.model
    x = m.embed_tokens(ids)
    T = ids.shape[0]

    def layer_fn(x, kd, vd, l):
        layer = m.layers[l]
        a = student_attention(model, l, x, pos, kd, vd, T)
        x = x + a
        xn = layer.post_attention_layernorm(x)
        return x + layer.mlp(xn)

    for l in range(len(m.layers)):
        if train:
            # recompute per-layer activations in backward — mandatory at T=8192
            # (attention matrices alone are GBs per layer otherwise)
            x = checkpoint(layer_fn, x, kds[l], vds[l], l, use_reentrant=False)
        else:
            x = layer_fn(x, kds[l], vds[l], l)
    return m.norm(x)


# ------------------------------------------------------- whitening contract
# Per TRAINING-SPEC plus these exact semantics (from the contract review):
# - keys: subtract rope-rotated mean mu BEFORE whitening — this is exactly why
#   DECODE-SPEC attention adds the rope-mean correction term back
# - per-layer per-side whitening matrices Lk, Lv [H, d, d_e] applied per head
#   (einsum nhd,hde->nhe), inverse via Li; per-side scalar scales w
# - target layout: [k-block (H*d flattened) | v-block] per layer; center
#   vector c subtracted columnwise before encoding, re-added at decode

def layer_target(k, v, pos, mu, Lk, Lv, wk, wv, theta, d, use_rope=True):
    """post-RoPE k/v [T, H, d] -> whitened target [T, 2*H*d] per contract."""
    km = k.float() - (rope_mean(mu, pos, theta, d) if use_rope else mu.float()[None])
    def side(x, Lm, w):
        y = torch.einsum("nhd,hde->nhe", x, Lm).reshape(len(x), -1)
        return y * w
    return torch.cat([side(km, Lk, wk), side(v.float(), Lv, wv)], 1)

def untarget(blk_k, blk_v, pos, mu, Lik, Liv, wk, wv, theta, d, H, use_rope=True):
    """inverse of layer_target: blocks [T, H*d] -> post-RoPE k/v [T, H, d]."""
    def inv(blk, Li, w):
        y = (blk / w).view(len(blk), H, -1)
        return torch.einsum("nhe,hed->nhd", y, Li)
    kmu = rope_mean(mu, pos, theta, d) if use_rope else mu.float()[None]
    k = inv(blk_k, Lik, wk) + kmu
    return k, inv(blk_v, Liv, wv)

def rope_mean(mu, pos, theta, d):
    """R_pos mu for mean key mu [H, d] at positions pos — HF rotate_half
    convention. Returns [T, H, d]. Contract: position-dependent only."""
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=mu.device, dtype=torch.float32) / d))
    f = pos.float()[:, None] * inv[None]                       # [T, d/2]
    cos = torch.cat([f, f], -1).cos()[None, :, :]              # [1, T, d]
    sin = torch.cat([f, f], -1).sin()[None, :, :]
    m = mu.float()[:, None, :]                                 # [H, 1, d]
    rot = torch.cat([-m[..., d // 2:], m[..., :d // 2]], -1)
    out = m * cos + rot * sin                                  # [H, T, d]
    return out.transpose(0, 1)                                 # [T, H, d]


# ------------------------------------------------------------- training step
class Whitening:
    """frozen per-layer whitening state. First-bootstrappable version:
    mu = per-head key means over calibration; L = identity; w = 1; c = target
    column means. Proper covariance whitening is a later refinement — the
    training/inference consistency is what correctness requires."""
    def __init__(self, L, H_kv, d, theta, device):
        self.L, self.H, self.d, self.theta = L, H_kv, d, theta
        eye = torch.eye(d, device=device)[None].repeat(H_kv, 1, 1)
        self.Lk = [eye.clone() for _ in range(L)]
        self.Lv = [eye.clone() for _ in range(L)]
        self.Lik = [eye.clone() for _ in range(L)]
        self.Liv = [eye.clone() for _ in range(L)]
        self.mu = [torch.zeros(H_kv, d, device=device) for _ in range(L)]
        self.wk = [1.0] * L; self.wv = [1.0] * L
        self.c = None  # [L, 2*H*d] column centers

def whiten_decode(l, zb, pair, idxs, wh, pos, use_rope=True):
    """decode layer l from rounded shared code zb [T, r] back to post-rope
    k/v [T, H_kv, d] — the student-pass readable form."""
    band = zb[:, idxs[l].to(zb.device)]                       # [T, r_layer]
    y = band @ pair.D[l]                                      # [T, 2*H*d]
    if wh.c is not None:
        y = y + wh.c[l]
    D = wh.H * wh.d
    k, v = untarget(y[:, :D], y[:, D:], pos, wh.mu[l], wh.Lik[l], wh.Liv[l],
                    wh.wk[l], wh.wv[l], wh.theta, wh.d, wh.H, use_rope=use_rope)
    return k, v

def train_step(model, pair, wh, idxs, ids, pos, window=WINDOW,
               codec_layers=None,
               backward: bool = True):
    """one full training step per TRAINING-SPEC. Returns (loss, backward-ready).
    Caller zeroes grads and steps the optimizer.
    codec_layers: subset of layer indices whose K/V pass through codes;
    other layers use exact K/V in the student (hybrid sliding/full wiring —
    sliding layers are exact within their window at training T and never
    interact with the codec). Default: all layers."""
    T = ids.shape[0]
    L = len(pair.E)
    use_codec = [True] * L if codec_layers is None else [l in codec_layers for l in range(L)]
    # 1. teacher pass — capture hidden inputs + teacher hidden
    xs, ht = capture_hidden(model, ids, pos)
    # 2. encode: targets from post-rope k/v, centred, scattered, rounded
    ys = []
    exact_kv = []
    for l in range(L):
        k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
        exact_kv.append((k, v))
        y = layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                         wh.wk[l], wh.wv[l], wh.theta, wh.d)
        ys.append(y - (wh.c[l] if wh.c is not None else 0))
    h = pair.encode(ys, idxs)
    zb = pair.round_ste(h).bfloat16().float()
    # 3. decode codec layers; exact k/v elsewhere -> student pass
    kds, vds = [], []
    for l in range(L):
        if use_codec[l]:
            k, v = whiten_decode(l, zb, pair, idxs, wh, pos)
        else:
            k, v = exact_kv[l]
        kds.append(k); vds.append(v)
    hs = student_hidden(model, ids, pos, kds, vds)
    # 4. KL past window with manual gradient injection — no logits graph
    loss_val, g = kl_grad(model, ht, hs, window)
    if backward:
        gfull = torch.cat([torch.zeros(window, g.shape[1], device=g.device), g], 0).to(hs.dtype)
        hs.backward(gfull)
    return loss_val

def kl_grad(model, ht, hs, window, chunk=512):
    """KL(teacher||student) mean past window AND its gradient wrt student
    hidden, computed chunkwise with zero graph retention — the only way
    T=8192 fits in 24GB: the autograd graph would retain [T, 151936] fp32
    logits+softmax tensors (~5GB/copy) otherwise. dKL/dz = p_s - p_t chained
    through lm_head. Returns (loss float, grad rows [T-window, embd])."""
    n = len(hs) - window
    g = torch.zeros(len(hs) - window, hs.shape[1], device=hs.device, dtype=torch.float32)
    total = 0.0
    with torch.no_grad():
        W = model.lm_head.weight  # bf16 in place — fp32 copy is a 1.5-7GB bomb
        for i in range(window, len(hs), chunk):
            zt = torch.nn.functional.linear(ht[i:i+chunk].to(W.dtype), W).float()
            zs = torch.nn.functional.linear(hs[i:i+chunk].to(W.dtype), W).float()
            pt, ps = zt.softmax(-1), zs.softmax(-1)
            total += float((pt * (zt.log_softmax(-1) - zs.log_softmax(-1))).sum()) / n
            dp = (ps - pt) / n
            g[i-window:i-window+len(dp)] = (dp.to(W.dtype) @ W).float()
            del zt, zs, pt, ps, dp
        del W
    return total, g


def kl_loss(model, ht, hs, window, chunk=512):
    """mean KL(teacher||student) at positions past window; hs keeps grad.
    Returns scalar loss tensor."""
    losses = []
    n = len(hs) - window
    for i in range(window, len(hs), chunk):
        lt = model.lm_head(ht[i:i+chunk]).float().log_softmax(-1).detach()
        ls = model.lm_head(hs[i:i+chunk]).float().log_softmax(-1)
        losses.append(torch.nn.functional.kl_div(ls, lt, log_target=True,
                                                 reduction="sum") / n)
    return sum(losses)


@torch.no_grad()
def calibrate_whitening(model, wh: Whitening, ids_list: list, device):
    """fill mu (per-head key means) and c (target column means) from
    calibration token sequences. L stays identity in this version — covariance
    whitening is a documented later refinement."""
    L = wh.L
    ksum = [torch.zeros(wh.H, wh.d, device=device) for _ in range(L)]
    ysum = [0 for _ in range(L)]
    cnt = 0
    for ids in ids_list:
        T = len(ids)
        pos = torch.arange(T, device=device)
        xs, _ = capture_hidden(model, ids, pos)
        for l in range(L):
            k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
            km = k.float()  # mu candidate: raw post-rope mean (mu inside target
            # removes rope-mean — the stored mu is the POSITION-ZERO mean key,
            # rope_mean rotates it per position)
            ksum[l] += km.sum(0)
        cnt += T
    for l in range(L):
        wh.mu[l] = (ksum[l] / cnt).to(device)
    # second pass for target column means with mu in place
    tsum = [None] * L
    cnt = 0
    for ids in ids_list:
        T = len(ids)
        pos = torch.arange(T, device=device)
        xs, _ = capture_hidden(model, ids, pos)
        for l in range(L):
            k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
            y = layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                             wh.wk[l], wh.wv[l], wh.theta, wh.d)
            tsum[l] = y.sum(0) if tsum[l] is None else tsum[l] + y.sum(0)
        cnt += T
    wh.c = [(tsum[l] / cnt).to(device) for l in range(L)]
    return wh


def band_slices(L: int, r: int, r_layer: int, g: int = 0, cyclic: bool = False):
    """per-layer code slice (g, start_l, b): layer l reads global [0,g) plus
    local band [start, start+b) wrapping mod (r-g) if cyclic. 64-aligned."""
    if r_layer >= r:
        return [(r, r, 0)] * L
    b = r_layer - g
    local_len = r - g
    span = local_len - b
    assert g % 64 == 0 and b % 64 == 0 and span >= 0
    if cyclic:
        return [(g, g + (round(l * local_len / max(1, L) / 64) * 64) % local_len, b)
                for l in range(L)]
    return [(g, g + round(l * span / max(1, L - 1) / 64) * 64, b) for l in range(L)]


def band_indices(slices, device, r: int = 0):
    out = []
    for g, s, b in slices:
        parts = []
        if g:
            parts.append(torch.arange(0, g, device=device, dtype=torch.long))
        if b:
            if r > 0 and s + b > r:
                local_len = r - g
                parts.append(g + (torch.arange(s - g, s - g + b, device=device,
                                               dtype=torch.long) % local_len))
            else:
                parts.append(torch.arange(s, s + b, device=device, dtype=torch.long))
        out.append(torch.cat(parts))
    return out


def solve_spd(G: torch.Tensor, B: torch.Tensor, ridge: float = 1e-3):
    """solve (G + ridge*mean(diag)*I) X = B via cholesky, fp64 in/out fp32."""
    d = G.shape[0]
    Gr = G + ridge * G.diagonal().mean() * torch.eye(d, dtype=G.dtype, device=G.device)
    L = torch.linalg.cholesky(Gr)
    return torch.cholesky_solve(B, L).float()


UNIFORM_STEP = {2: 2.0, 4: 2.0, 16: 2.0}  # odd-level grids are step-2 by construction


def quantize_odd(h: torch.Tensor, levels: int = 16) -> torch.Tensor:
    top = levels - 1
    return (2 * torch.round((h + top) / 2) - top).clamp(-top, top)


@torch.no_grad()
def start_band(model, wh: Whitening, ids_chunks: list, pos_chunks: list,
               r: int, r_layer: int, g: int, levels: int = 16,
               cyclic: bool = False, sinks: int = 4, device='cpu'):
    """residual-PCA + exact ridge initializer (clean-room from oracle spec):
    collect whitened targets over position-spanning chunks, factor residual
    energy bucket-by-bucket into quantized codes, then exact joint least-squares
    D per layer slice and scaled banded pseudo-inverse E. Returns (E_list, D_list, idxs, rel_err)."""
    L = wh.L
    slices = band_slices(L, r, r_layer, g, cyclic=cyclic)
    idxs = band_indices(slices, torch.device(device), r=r)
    # collect centred targets
    Y0 = [[] for _ in range(L)]
    for ids, pos in zip(ids_chunks, pos_chunks):
        xs, _ = capture_hidden(model, ids, pos)
        for l in range(L):
            k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
            y = layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                             wh.wk[l], wh.wv[l], wh.theta, wh.d)
            y = y - wh.c[l][None, :]  # centre by column means
            Y0[l].append(y[sinks:].half())
    Y0 = [torch.cat(ys, 0) for ys in Y0]
    return start_band_from_targets(Y0, L, wh.H, wh.d, r, r_layer, g, levels,
                                   cyclic, sinks, device)


@torch.no_grad()
def start_band_from_targets(Y0, L, H, d, r, r_layer, g, levels=16,
                            cyclic=False, sinks=4, device='cpu', active=None):
    """the residual-PCA + exact ridge core: factor whitened targets into
    quantized codes. active: layers participating in the codec (others are
    skipped in bucket factoring but still get least-squares D/E so the wiring
    stays uniform)."""
    D2 = 2 * H * d
    slices = band_slices(L, r, r_layer, g, cyclic=cyclic)
    idxs = band_indices(slices, torch.device(device), r=r)
    act_all = list(range(L)) if active is None else sorted(active)
    Yres = [y.clone() if torch.is_tensor(y) else None for y in Y0]  # fp16 storage — fp32 only in transients; hybrid: non-codec layers carry no data
    N = len(Y0[act_all[0]])  # hybrid: layer 0 may carry no data
    Z = torch.zeros(N, r, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    buckets = []
    if g > 0:
        buckets.append((0, g, act_all))
    step_b = 128 if r_layer < r else 256
    if r_layer >= r:
        buckets = [(0, r, act_all)]
    else:
        for c0 in range(g, r, step_b):
            k = min(step_b, r - c0)
            act = [l for l in act_all if bool((idxs[l] == c0).any())]
            if act:
                buckets.append((c0, k, act))
    for c0, k, act in buckets:
        qdim = min(N, k + 32)
        Q = torch.zeros(N, qdim, device=device)
        for l in act:
            Om = torch.randn(D2, qdim, device=device, generator=gen)
            Q.add_(Yres[l].float() @ Om)
        Q = torch.linalg.qr(Q)[0]
        for _ in range(2):
            Qn = torch.zeros_like(Q)
            for l in act:
                Bl = Yres[l].float().T @ Q
                Qn.add_(Yres[l].float() @ Bl)
            Q = torch.linalg.qr(Qn)[0]
        B_cat = torch.cat([Yres[l].float().T @ Q for l in act], 0)
        _, Sval, Vh = torch.linalg.svd(B_cat, full_matrices=False)
        u = Q @ (Vh[:k].T * Sval[:k])
        step = 2.0 * u.std(0).clamp_min(1e-12)
        zb = (2 * torch.floor(u / step + levels / 2).clamp(0, levels - 1)
              - (levels - 1))
        Z[:, c0:c0 + k] = zb
        Gsub = (zb.T @ zb).double()
        for l in act:
            Dl = solve_spd(Gsub, (zb.T @ Yres[l].float()).double())
            Yres[l] = (Yres[l].float() - zb @ Dl).half()
    # final exact joint least-squares D per layer slice + scaled banded pinv E
    D_list = [None] * L
    G_all = torch.zeros(r, r, dtype=torch.float64, device=device)
    for l in act_all:
        Zl = Z[:, idxs[l]]
        Dl = solve_spd((Zl.T @ Zl).double(), (Zl.T @ Y0[l].float()).double())
        D_list[l] = Dl
        G_all[idxs[l][:, None], idxs[l]] += (Dl @ Dl.T).double()
    G_all += 1e-3 * G_all.diagonal().mean() * torch.eye(r, dtype=torch.float64, device=device)
    G_inv = torch.cholesky_inverse(torch.linalg.cholesky(G_all))
    E_list = [None] * L
    for l in act_all:
        E_list[l] = (D_list[l].double().T @ G_inv[idxs[l][:, None], idxs[l]]).float().contiguous()
    # scale E to use the full int4 range, requantize, refit D on quantized codes
    H_hat = torch.zeros(N, r, device=device)
    for l in act_all:
        H_hat.index_add_(1, idxs[l], Y0[l].float() @ E_list[l])
    sign = torch.where((Z * H_hat).sum(0) >= 0, 1.0, -1.0)
    alpha = sign * Z.std(0) / H_hat.std(0).clamp_min(1e-8)
    for l in act_all:
        E_list[l].mul_(alpha[idxs[l]][None, :])
    Z_dep = quantize_odd(H_hat * alpha[None, :], levels)
    for l in act_all:
        D_list[l] = solve_spd((Z_dep[:, idxs[l]].T @ Z_dep[:, idxs[l]]).double(),
                              (Z_dep[:, idxs[l]].T @ Y0[l].float()).double())
    num = den = 0.0
    for l in act_all:
        y = Y0[l].float()
        num += float((y - Z_dep[:, idxs[l]] @ D_list[l]).pow(2).sum())
        den += float(y.pow(2).sum())
    rel_err = (num / den) ** 0.5
    return E_list, D_list, idxs, rel_err


# ---------- data pipeline ----------

def wiki_tokens(tok, split: str = 'train', cache_dir: str = '/tmp/kvbits-data'):
    """wikitext-2 raw tokens, cached as npy. matches oracle data source."""
    import os, numpy as np
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f'wiki_{split}.npy')
    if not os.path.exists(path):
        from datasets import load_dataset
        rows = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split=split)['text']
        text = '\n\n'.join(rows)
        np.save(path, np.array(tok(text)['input_ids'], dtype=np.int32))
    return torch.from_numpy(np.load(path).astype(np.int64))


def python_tokens(tok, n: int = 2_000_000, cache_dir: str = '/tmp/kvbits-data',
                  venv_root: str = '/tmp/kvbits-venv/lib'):
    """python source tokens from installed packages, max 4096 per file,
    sha1-ordered, deduped — matches oracle data source."""
    import os, glob, hashlib, numpy as np
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f'python_{n}.npy')
    if not os.path.exists(path):
        files = sorted(glob.glob(os.path.join(venv_root, '**', '*.py'), recursive=True),
                       key=lambda f: hashlib.sha1(os.path.relpath(f, venv_root).encode()).hexdigest())
        ids, seen = [], set()
        for f in files:
            try:
                t = open(f, errors='ignore').read()
            except OSError:
                continue
            key = hashlib.sha1(t.encode(errors='ignore')).hexdigest()
            if len(t) < 500 or key in seen:
                continue
            seen.add(key)
            ids += tok(t[:40_000])['input_ids'][:4096]
            if len(ids) >= n:
                break
        np.save(path, np.array(ids[:n], dtype=np.int32))
    return torch.from_numpy(np.load(path).astype(np.int64))


# ---------- training loop (clean-room from oracle contract) ----------
# constants: T=8192 S_POS=32768 LOCK_STEPS=40 HELD=100000 REPEAT=2048 SINKS=4
import numpy as np

T_SEQ, S_POS, LOCK_STEPS, HELD, REPEAT, SINKS = 8192, 32768, 40, 100000, 2048, 4


def sample_positions(rng: np.random.Generator, T: int, jump: bool = False,
                     device='cpu', s_pos: int = S_POS, rep: int = REPEAT) -> torch.Tensor:
    """first tokens at 0, rest up to s_pos; jump=True: half contiguous, half with
    a gap before the repeat tail so far queries attend across long distances."""
    p = torch.arange(T, device=device)
    if not jump:
        p[SINKS:] += int(rng.integers(0, s_pos - T + 1))
        return p
    if rng.random() < 0.5:
        off = int(np.clip(rng.integers(-T // 2, s_pos - T // 2 + 1), 0, s_pos - T))
        p[SINKS:] += off
    else:
        split = T - rep
        hi_off = int(rng.integers(0, s_pos - T + 1))
        lo_off = int(rng.integers(0, hi_off + 1))
        p[SINKS:split] += lo_off
        p[split:] += hi_off
    return p


def sample_seq(src: list, i: int, rng: np.random.Generator, T: int,
               held: bool = False, jump: bool = False, device='cpu',
               s_pos: int = S_POS, rep: int = REPEAT):
    """T tokens of one source in rotation; each source's last HELD tokens are
    never trained on."""
    x = src[i % len(src)]
    lo, hi = (len(x) - HELD, len(x) - T) if held else (0, len(x) - HELD - T)
    o = int(rng.integers(lo, hi + 1))
    return x[o:o + T].to(device), sample_positions(rng, T, jump=jump and not held, device=device, s_pos=s_pos, rep=rep)


def repeat_tail(ids: torch.Tensor, n: int, rng: np.random.Generator) -> torch.Tensor:
    """last n tokens become passages copied from earlier in the same sequence,
    forcing reliance on coded memory. no labels — loss is still KL to the
    full-cache teacher."""
    T = len(ids)
    x, at = ids.clone(), T - n
    while at < T:
        m = int(rng.integers(32, 257))
        o = int(rng.integers(0, T - n - m + 1))
        k = min(m, T - at)
        x[at:at + k] = ids[o:o + k]
        at += k
    return x


@torch.no_grad()
def loss_only(model, pair, wh, idxs, ids, pos, window=WINDOW, start: int = 0,
              codec_layers=None):
    """no-grad student KL vs teacher + at_limit fraction (codes pinned at +-15).
    start: only score positions >= start (used for the repeat tail)."""
    T = ids.shape[0]
    L = len(pair.E)
    use_codec = [True] * L if codec_layers is None else [l in codec_layers for l in range(L)]
    xs, ht = capture_hidden(model, ids, pos)
    ys = []
    exact_kv = []
    for l in range(L):
        k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
        exact_kv.append((k, v))
        y = layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                         wh.wk[l], wh.wv[l], wh.theta, wh.d)
        ys.append(y - (wh.c[l] if wh.c is not None else 0))
    h = pair.encode(ys, idxs)
    z = quantize_odd(h, pair.levels)
    at_limit = float((z.abs() == pair.levels - 1).float().mean())
    kds, vds = [], []
    for l in range(L):
        if use_codec[l]:
            k, v = whiten_decode(l, z.bfloat16().float(), pair, idxs, wh, pos)
        else:
            k, v = exact_kv[l]
        kds.append(k); vds.append(v)
    hs = student_hidden(model, ids, pos, kds, vds)
    lo = max(window, start)
    n = len(hs) - lo
    loss = 0.0
    for i in range(lo, len(hs), 512):
        lt = model.lm_head(ht[i:i+512]).float().log_softmax(-1)
        ls = model.lm_head(hs[i:i+512]).float().log_softmax(-1)
        loss += float(torch.nn.functional.kl_div(ls, lt, log_target=True,
                                                 reduction="sum")) / n
    return loss, at_limit


def held_out(model, pair, wh, idxs, src: list, n: int = 12, device='cpu',
             T_eval: int = 0, n_rep: int = 6,
             codec_layers=None, loss_fn=None):
    """fixed validation: mean KL over n held sequences (never-trained tail
    region) + repeats KL on the copy-forced tail of n_rep more + at_limit.
    T_eval caps eval length — full T=8192 costs minutes per sequence on P40."""
    rng = np.random.default_rng(1)
    T = T_eval or (T_SEQ if len(src[0]) > T_SEQ + HELD else min(2048, len(src[0]) - HELD - 1))
    r = []
    for i in range(n):
        ids, pos = sample_seq(src, i, rng, T, held=True, device=device)
        r.append((loss_fn or loss_only)(model, pair, wh, idxs, ids, pos, codec_layers=codec_layers))
    rng2 = np.random.default_rng(2)
    copy_kl = []
    for i in range(n_rep):
        ids, pos = sample_seq(src, i, rng2, T, held=True, device=device)
        rep = repeat_tail(ids, min(REPEAT, T // 4), rng2)
        copy_kl.append((loss_fn or loss_only)(model, pair, wh, idxs, rep, pos,
                                 start=T - min(REPEAT, T // 4), codec_layers=codec_layers)[0])
    return {'kl': round(float(np.mean([x[0] for x in r])), 4),
            'repeats': round(float(np.mean(copy_kl)), 4),
            'at_limit': round(float(np.mean([x[1] for x in r])), 4)}



def train_loop(model, pair, wh, idxs, src: list, steps: int, lr: float, total: int,
               device='cpu', pos_jump: bool = False, rep: int = 0,
               log_fn=print, ckpt_fn=None, T: int = T_SEQ, s_pos: int = S_POS,
               opt_state: dict = None,
               codec_layers: list = None,
               step_fn=None):
    """Adam with per-coordinate relative scaling: each code coordinate learns at
    lr times its own mean scale — uniform relative speed. warmup 20, cosine to 10%."""
    params = list(pair.E) + list(pair.D)
    se = torch.zeros(pair.r, device=device)
    sd = torch.zeros(pair.r, device=device)
    cnt = torch.zeros(pair.r, device=device)
    with torch.no_grad():
        for E, D, ix in zip(pair.E, pair.D, idxs):
            se.index_add_(0, ix.to(device), E.abs().mean(0).to(device))
            sd.index_add_(0, ix.to(device), D.abs().mean(1).to(device))
            cnt.index_add_(0, ix.to(device), torch.ones(len(ix), device=device))
    se = (se / cnt.clamp_min(1)).clamp_min(1e-8)
    sd = (sd / cnt.clamp_min(1)).clamp_min(1e-8)
    rel = [se[ix.to(device)][None, :] for ix in idxs] + \
          [sd[ix.to(device)][:, None] for ix in idxs]
    for p in params:
        p.requires_grad_(True)
    if opt_state and 'm' in opt_state:
        m = [mi.to(device) for mi in opt_state['m']]
        s2 = [si.to(device) for si in opt_state['s2']]
    else:
        m = [torch.zeros_like(p) for p in params]
        s2 = [torch.zeros_like(p) for p in params]
    b1, b2 = 0.9, 0.999
    rng, rng2 = np.random.default_rng(0), np.random.default_rng(3)
    step, curve = 0, []
    while step < steps:
        ids, pos = sample_seq(src, step, rng, T, jump=pos_jump, device=device,
                              s_pos=s_pos, rep=rep)
        if rep and rep <= T // 2:
            ids = repeat_tail(ids, rep, rng2)
        loss_val = (step_fn or train_step)(model, pair, wh, idxs, ids, pos, codec_layers=codec_layers)
        curve.append(float(loss_val))
        step += 1
        a = lr * min(1.0, step / 20) * (0.1 + 0.45 * (1 + np.cos(np.pi * step / total)))
        with torch.no_grad():
            for p, mi, si, ri in zip(params, m, s2, rel):
                g = p.grad
                if g is None:
                    continue
                mi.lerp_(g, 1 - b1)
                si.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_(ri * mi / ((si / (1 - b2 ** step)).sqrt() + 1e-20),
                       alpha=a / (1 - b1 ** step))
                p.grad = None
        if step % LOCK_STEPS == 0 or step == steps:
            mean_kl = float(np.mean(curve[-LOCK_STEPS:]))
            log_fn({'step': step, 'train_kl': round(mean_kl, 4)})
            if ckpt_fn:
                ckpt_fn(pair, step, opt_state={'m': [mi.cpu() for mi in m],
                                               's2': [si.cpu() for si in s2]})
    return curve


# ---------- full whitening frame (query/value metric weighted) ----------

def sqrt_metric(A: torch.Tensor, floor: float = 1e-4):
    """symmetric root: ||r||_A^2 = ||r L||^2. floor keeps L invertible."""
    lam, U = torch.linalg.eigh(A.double())
    lam = lam.clamp_min(floor * lam.mean())
    L = (U * lam.sqrt()) @ U.T
    Li = (U / lam.sqrt()) @ U.T
    return L.float(), Li.float()


def value_metric_qwen3(model, layer: int):
    """per-kv-head metric: value error reaches residual stream through o_proj
    of every query head in the group. returns [H_kv, d, d] normalized."""
    attn = model.model.layers[layer].self_attn
    H_q = attn.q_proj.weight.shape[0] // attn.head_dim
    H_kv = attn.k_proj.weight.shape[0] // attn.head_dim
    G = H_q // H_kv
    d = attn.head_dim
    W = attn.o_proj.weight.float()  # [embd, H_q*d]
    blocks = W.view(W.shape[0], H_kv, G, d)
    A = torch.einsum('ohgd,ohge->hde', blocks, blocks)
    return A * d / A.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]


def rope_rotate(mu: torch.Tensor, pos: torch.Tensor, theta: float, d: int,
                inv_freq: torch.Tensor = None):
    """R_p mu at positions pos for per-head mu [H, d] -> [H, T, d],
    HF rotate_half convention."""
    if inv_freq is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=mu.device,
                                                 dtype=torch.float32) / d))
    inv = inv_freq.to(device=mu.device, dtype=torch.float32)
    f = pos.float()[:, None] * inv[None]
    cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
    m = mu.float()[:, None, :]
    rot = torch.cat([-m[..., d // 2:], m[..., :d // 2]], -1)
    return m * cos[None] + rot * sin[None]


@torch.no_grad()
def build_frame(model, wh: Whitening, ids_chunks: list, pos_chunks: list,
                sinks: int = 4, device='cpu'):
    """the full whitening frame: per-head query metric (E[qq^T]) and value
    metric (o_proj geometry) sqrt roots, pre-rope mean keys, per-block scales
    and column means. fills wh.Lk/Lv/Lik/Liv/mu/wk/wv/c in place."""
    L = wh.L
    H, d = wh.H, wh.d
    g_q = model.config.num_attention_heads // H
    # pass 1: collect keys/values/queries second moments
    Sq = [torch.zeros(H, d, d, dtype=torch.float64) for _ in range(L)]
    K_all = [[] for _ in range(L)]
    V_all = [[] for _ in range(L)]
    pos_all = []
    for ids, pos in zip(ids_chunks, pos_chunks):
        xs, _ = capture_hidden(model, ids, pos)
        for l in range(L):
            layer = model.model.layers[l].self_attn
            x = xs[l].float()
            k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
            T = x.shape[0]
            q = layer.q_proj(x.to(layer.q_proj.weight.dtype)).float()
            q = q.view(T, H, g_q, d)  # [T, H_kv, g, d]
            qf = q[sinks:]
            Sq[l] += torch.einsum('nhgd,nhge->hde', qf.double(), qf.double()).cpu()
            K_all[l].append(k[sinks:].float().cpu())
            V_all[l].append(v[sinks:].float().cpu())
        pos_all.append(pos[sinks:].cpu())
    pos_cat = torch.cat(pos_all)
    n_tot = len(pos_cat)
    inv_freq = model.model.rotary_emb.inv_freq.detach().float().cpu()
    wk_list, wv_list, c_list = [], [], []
    for l in range(L):
        kl = torch.cat(K_all[l], 0)
        vl = torch.cat(V_all[l], 0)
        # pre-rope mean: mu = mean_t(R_p^T k_t); inverse rotation = cos*k - rot*sin
        mu = torch.zeros(H, d)
        for i in range(0, len(kl), 8192):
            p = pos_cat[i:i+8192]
            kk = kl[i:i+8192].reshape(-1, H, d)  # [n, H, d]
            # R_p rows: rotate each basis vector — equivalent: derotate keys by -p
            # mu = mean over n of R_p^T k. R_p^T k computed by inverse rotation:
            f = p.float()[:, None] * inv_freq[None]
            cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()  # [n, d]
            kh = kk.permute(1, 0, 2)  # [H, n, d]
            rot = torch.cat([-kh[..., d//2:], kh[..., :d//2]], -1)
            # inverse rotation: cos*k - sin*rot(half-sign-flipped)
            mu += (kh * cos[None] - rot * sin[None]).sum(1)
        mu /= n_tot
        wh.mu[l] = mu.to(device)
        Ak = (Sq[l] / (n_tot * g_q)).float()
        Av = value_metric_qwen3(model, l).cpu()
        Lk = [sqrt_metric(Ak[h]) for h in range(H)]
        Lv = [sqrt_metric(Av[h]) for h in range(H)]
        wh.Lk[l] = torch.stack([x[0] for x in Lk]).to(device)
        wh.Lv[l] = torch.stack([x[0] for x in Lv]).to(device)
        wh.Lik[l] = torch.stack([x[1] for x in Lk]).to(device)
        wh.Liv[l] = torch.stack([x[1] for x in Lv]).to(device)
        # scales + column means in whitened space
        kk = kl.reshape(-1, H, d).permute(1, 0, 2)  # [H, n, d]
        k0 = kk - rope_rotate(mu, pos_cat, wh.theta, d, inv_freq)
        yk = torch.einsum('hnd,hde->hne', k0, wh.Lk[l].cpu()).permute(1, 0, 2).reshape(n_tot, -1)
        vv = vl.reshape(-1, H, d).permute(1, 0, 2)
        yv = torch.einsum('hnd,hde->hne', vv, wh.Lv[l].cpu()).permute(1, 0, 2).reshape(n_tot, -1)
        wk = float(1.0 / (yk - yk.mean(0)).pow(2).sum(1).mean().sqrt())
        wv = float(1.0 / (yv - yv.mean(0)).pow(2).sum(1).mean().sqrt())
        wk_list.append(wk); wv_list.append(wv)
        c_list.append(torch.cat([yk.mean(0) * wk, yv.mean(0) * wv]))
        del kl, vl, kk, k0, yk, vv, yv
    wh.wk = wk_list
    wh.wv = wv_list
    wh.c = [c.to(device) for c in c_list]
    return wh


# ---------- attention dtype configuration ----------
# fp32: required on Pascal (sm61) — bf16 has no mem-efficient kernel there.
# bf16: correct on ROCm/RDNA — native mem-efficient/flash paths, half memory.
ATTN_DTYPE = torch.float32
ATTN_BACKENDS = None  # None = let torch pick; else list for sdpa_kernel


def configure_attention(dtype, backends=None):
    global ATTN_DTYPE, ATTN_BACKENDS
    ATTN_DTYPE = dtype
    ATTN_BACKENDS = backends


def probe_attention_dtype(device):
    """pick (dtype, backends) by testing backward-capable kernels — training
    needs backward. ROCm/RDNA: bf16 flash+memeff work, fp32 has no kernels.
    Pascal sm61: only fp32 mem-efficient. Returns (dtype, backends)."""
    if not torch.cuda.is_available():
        return torch.float32, None
    from torch.nn.attention import sdpa_kernel, SDPBackend

    def backward_ok(dtype, backend):
        q = torch.randn(1, 8, 64, 128, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(1, 2, 64, 128, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(1, 2, 64, 128, device=device, dtype=dtype, requires_grad=True)
        try:
            with sdpa_kernel([backend]):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                o.sum().backward()
            torch.cuda.synchronize()
            return True
        except RuntimeError:
            return False

    if backward_ok(torch.bfloat16, SDPBackend.FLASH_ATTENTION):
        return torch.bfloat16, [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    if backward_ok(torch.bfloat16, SDPBackend.EFFICIENT_ATTENTION):
        return torch.bfloat16, [SDPBackend.EFFICIENT_ATTENTION]
    return torch.float32, [SDPBackend.EFFICIENT_ATTENTION]


# ---------- transformers attention hook: fp32 mem-efficient ----------
# On Pascal sm61 the bf16 path falls to the math backend, materializing
# [H,T,T] fp32 — 8.6GB per layer at T=8192. fp32 inputs unlock the
# memory-efficient kernel (never materializes). Output cast back to bf16 —
# same rounding as the native path, fp32 accumulation is strictly better.

def fp32mem_attention_forward(module, query, key, value, attention_mask,
                              scaling, dropout=0.0, **kwargs):
    is_causal = query.shape[2] > 1 and attention_mask is None
    qdtype = query.dtype
    o = torch.nn.functional.scaled_dot_product_attention(
        query.to(ATTN_DTYPE), key.to(ATTN_DTYPE), value.to(ATTN_DTYPE),
        attn_mask=attention_mask,
        dropout_p=dropout, is_causal=is_causal, scale=scaling,
        enable_gqa=(query.shape[1] != key.shape[1]))
    return o.transpose(1, 2).contiguous().to(qdtype), None


def register_fp32mem_attention(name: str = 'fp32mem'):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if hasattr(ALL_ATTENTION_FUNCTIONS, 'register'):
        ALL_ATTENTION_FUNCTIONS.register(name, fp32mem_attention_forward)
    ALL_ATTENTION_FUNCTIONS[name] = fp32mem_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        sdpa_mask = ALL_MASK_ATTENTION_FUNCTIONS['sdpa']
        if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, 'register'):
            ALL_MASK_ATTENTION_FUNCTIONS.register(name, sdpa_mask)
        ALL_MASK_ATTENTION_FUNCTIONS[name] = sdpa_mask
    except (ImportError, KeyError):
        pass


# ---------- artifact export: fold trained E/D into the published codec format ----------

def export_codec(pair, wh: Whitening, idxs, slices, path: str,
                 levels: int = 16, H_q: int = 32, sinks: int = 4,
                 window: int = 128, block: int = 16, cyclic: bool = True,
                 inv_freq: torch.Tensor = None):
    """fold whitening into fp16 runtime matrices — the published artifact format.
    WK folds LiK*(log2e/sqrt(d)/wK) per head, WV folds LiV/wV; E_f folds L*w
    into encode side; e_bias accumulates -c@E per code variable."""
    import math
    L = wh.L
    H, d = wh.H, wh.d
    D = H * d
    r = pair.r
    r_layer = pair.r_layer
    scale = math.log2(math.e) / d ** 0.5
    layers = []
    E_f, sE = [], []
    e_bias = torch.zeros(r, dtype=torch.float32)
    for l in range(L):
        El = pair.E[l].detach().float().cpu()   # [2Hd, r_layer]
        Dl = pair.D[l].detach().float().cpu()   # [r_layer, 2Hd]
        c_l = wh.c[l].float().cpu()
        e_bias.index_add_(0, idxs[l].cpu(), -(c_l @ El))
        LK, LV = wh.Lk[l].float().cpu(), wh.Lv[l].cpu()
        LiK, LiV = wh.Lik[l].float().cpu(), wh.Liv[l].float().cpu()
        wK, wV = float(wh.wk[l]), float(wh.wv[l])
        # encode side: fold L*w into E
        EK = torch.einsum('hde,her->hdr', LK, El[:D].view(H, d, r_layer)).reshape(D, r_layer) * wK
        EV = torch.einsum('hde,her->hdr', LV, El[D:].view(H, d, r_layer)).reshape(D, r_layer) * wV
        Ef = torch.cat([EK, EV], 0)
        sc = float(Ef.abs().max().clamp_min(1e-8))
        E_f.append((Ef / sc).half().contiguous())
        sE.append(sc)
        # decode side: fold Li/w into WK/WV with nibble-ordered rows
        Wk_raw, Wv_raw = Dl[:, :D], Dl[:, D:]
        Wk_ord = torch.cat([Wk_raw[0::2], Wk_raw[1::2]]).view(-1, H, d)
        Wv_ord = torch.cat([Wv_raw[0::2], Wv_raw[1::2]]).view(-1, H, d)
        MK = torch.einsum('hed,rhe->hdr', LiK, Wk_ord) * (scale / wK)
        MV = torch.einsum('rhe,hed->hrd', Wv_ord, LiV) / wV
        sK = MK.abs().amax((1, 2)).clamp_min(1e-8)
        sV = MV.abs().amax((1, 2)).clamp_min(1e-8)
        WK = (MK / sK[:, None, None]).half().contiguous()
        WV = (MV / sV[:, None, None]).half().contiguous()
        cK, cV = c_l[:D], c_l[D:]
        cK_f = torch.einsum('hed,he->hd', LiK, cK.view(H, d)) * (scale / wK)
        cV_f = torch.einsum('he,hed->hd', cV.view(H, d), LiV) / wV
        g2, s2 = slices[l][0] // 2, slices[l][1] // 2
        layers.append({'WK': WK, 'WV': WV, 'sK': sK.contiguous(), 'sV': sV.contiguous(),
                       'cK_f': cK_f.contiguous(), 'cV_f': cV_f.contiguous(),
                       'cK': cK, 'cV': cV, 'mu': wh.mu[l].float().cpu(),
                       'g2': g2, 's2': s2})
    torch.save({
        'layers': layers, 'E_f': E_f, 'sE': sE, 'e_bias': e_bias,
        'r': r, 'r_layer': r_layer, 'g': slices[0][0], 'levels': levels,
        'theta': wh.theta, 'H_kv': H, 'H_q': H_q, 'd': d,
        'sinks': sinks, 'window': window, 'block': block, 'slices': slices,
        'inv_freq': None if inv_freq is None else inv_freq.cpu(),
        'cyclic': cyclic,
    }, path)
    return path
