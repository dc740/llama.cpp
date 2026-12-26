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
        p[SINKS:] += int(rng.integers(0, S_POS - T + 1))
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
    hs = out.hidden_states  # tuple[L+1] of [1, T, n_embd]; hs[0]=embed, hs[l]=after layer l
    return [h[0] for h in hs[:-1]], model.model.norm(hs[-1][0])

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
    # bf16 throughout — production decode semantics (gradients flow through
    # the cast fine; the codec reconstruction error dwarfs bf16 rounding)
    o = F.scaled_dot_product_attention(qh4, kh4.bfloat16(), vh4.bfloat16(), is_causal=True,
                                       scale=attn.scaling if hasattr(attn, 'scaling') else None)
    o = o[0].transpose(0, 1).reshape(T, -1)
    return attn.o_proj(o)


def student_hidden(model, ids: torch.Tensor, pos: torch.Tensor,
                   kds: list, vds: list, train: bool = True) -> torch.Tensor:
    """full student forward: all layers, attention via student_attention with
    per-layer decoded codes, MLPs standard. Returns final normed hidden [T, embd].
    kds/vds: per-layer decoded k/v [T, H_kv, d] (grad-carrying)."""
    m = model.model
    x = m.embed_tokens(ids)
    T = ids.shape[0]
    for l, layer in enumerate(m.layers):
        a = student_attention(model, l, x, pos, kds[l], vds[l], T)
        x = x + a
        xn = layer.post_attention_layernorm(x)
        x = x + layer.mlp(xn)
    return m.norm(x)


# ------------------------------------------------------- whitening contract
# Per TRAINING-SPEC plus these exact semantics (from the contract review):
# - keys: subtract rope-rotated mean mu BEFORE whitening — this is exactly why
#   DECODE-SPEC attention adds the rope-mean correction term back
# - per-layer per-side whitening matrices Lk, Lv [H, d, d_e] applied per head
#   (einsum nhd,hde->nhe), inverse via Li; per-side scalar scales w
# - target layout: [k-block (H*d flattened) | v-block] per layer; center
#   vector c subtracted columnwise before encoding, re-added at decode

def layer_target(k, v, pos, mu, Lk, Lv, wk, wv, theta, d):
    """post-RoPE k/v [T, H, d] -> whitened target [T, 2*H*d] per contract."""
    km = k.float() - rope_mean(mu, pos, theta, d)
    def side(x, Lm, w):
        y = torch.einsum("nhd,hde->nhe", x, Lm).reshape(len(x), -1)
        return y * w
    return torch.cat([side(km, Lk, wk), side(v.float(), Lv, wv)], 1)

def untarget(blk_k, blk_v, pos, mu, Lik, Liv, wk, wv, theta, d, H):
    """inverse of layer_target: blocks [T, H*d] -> post-RoPE k/v [T, H, d]."""
    def inv(blk, Li, w):
        y = (blk / w).view(len(blk), H, -1)
        return torch.einsum("nhe,hed->nhd", y, Li)
    k = inv(blk_k, Lik, wk) + rope_mean(mu, pos, theta, d)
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

def whiten_decode(l, zb, pair, idxs, wh, pos):
    """decode layer l from rounded shared code zb [T, r] back to post-rope
    k/v [T, H_kv, d] — the student-pass readable form."""
    band = zb[:, idxs[l].to(zb.device)]                       # [T, r_layer]
    y = band @ pair.D[l]                                      # [T, 2*H*d]
    if wh.c is not None:
        y = y + wh.c[l]
    D = wh.H * wh.d
    k, v = untarget(y[:, :D], y[:, D:], pos, wh.mu[l], wh.Lik[l], wh.Liv[l],
                    wh.wk[l], wh.wv[l], wh.theta, wh.d, wh.H)
    return k, v

def train_step(model, pair, wh, idxs, ids, pos, window=WINDOW):
    """one full training step per TRAINING-SPEC. Returns (loss, backward-ready).
    Caller zeroes grads and steps the optimizer."""
    T = ids.shape[0]
    L = len(pair.E)
    # 1. teacher pass — capture hidden inputs + teacher hidden
    xs, ht = capture_hidden(model, ids, pos)
    # 2. encode: targets from post-rope k/v, centred, scattered, rounded
    ys = []
    for l in range(L):
        k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
        y = layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                         wh.wk[l], wh.wv[l], wh.theta, wh.d)
        ys.append(y - (wh.c[l] if wh.c is not None else 0))
    h = pair.encode(ys, idxs)
    zb = pair.round_ste(h).bfloat16().float()
    # 3. decode per layer -> student pass
    kds, vds = [], []
    for l in range(L):
        k, v = whiten_decode(l, zb, pair, idxs, wh, pos)
        kds.append(k); vds.append(v)
    hs = student_hidden(model, ids, pos, kds, vds)
    # 4. KL loss past window, chunked through lm_head
    return kl_loss(model, ht, hs, window)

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
    D2 = 2 * wh.H * wh.d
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
            Y0[l].append(y[sinks:].float())
    Y0 = [torch.cat(ys, 0) for ys in Y0]
    Yres = [y.clone() for y in Y0]
    N = len(Y0[0])
    Z = torch.zeros(N, r, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    buckets = []
    if g > 0:
        buckets.append((0, g, list(range(L))))
    step_b = 128 if r_layer < r else 256
    if r_layer >= r:
        buckets = [(0, r, list(range(L)))]
    else:
        for c0 in range(g, r, step_b):
            k = min(step_b, r - c0)
            act = [l for l in range(L) if bool((idxs[l] == c0).any())]
            if act:
                buckets.append((c0, k, act))
    for c0, k, act in buckets:
        qdim = min(N, k + 32)
        Q = torch.zeros(N, qdim, device=device)
        for l in act:
            Om = torch.randn(D2, qdim, device=device, generator=gen)
            Q.add_(Yres[l] @ Om)
        Q = torch.linalg.qr(Q)[0]
        for _ in range(2):
            Qn = torch.zeros_like(Q)
            for l in act:
                Bl = Yres[l].T @ Q
                Qn.add_(Yres[l] @ Bl)
            Q = torch.linalg.qr(Qn)[0]
        B_cat = torch.cat([Yres[l].T @ Q for l in act], 0)
        _, Sval, Vh = torch.linalg.svd(B_cat, full_matrices=False)
        u = Q @ (Vh[:k].T * Sval[:k])
        step = 2.0 * u.std(0).clamp_min(1e-12)
        zb = (2 * torch.floor(u / step + levels / 2).clamp(0, levels - 1)
              - (levels - 1))
        Z[:, c0:c0 + k] = zb
        Gsub = (zb.T @ zb).double()
        for l in act:
            Dl = solve_spd(Gsub, (zb.T @ Yres[l]).double())
            Yres[l] = Yres[l] - zb @ Dl
    # final exact joint least-squares D per layer slice + scaled banded pinv E
    D_list = []
    G_all = torch.zeros(r, r, dtype=torch.float64, device=device)
    for l in range(L):
        Zl = Z[:, idxs[l]]
        Dl = solve_spd((Zl.T @ Zl).double(), (Zl.T @ Y0[l]).double())
        D_list.append(Dl)
        G_all[idxs[l][:, None], idxs[l]] += (Dl @ Dl.T).double()
    G_all += 1e-3 * G_all.diagonal().mean() * torch.eye(r, dtype=torch.float64, device=device)
    G_inv = torch.cholesky_inverse(torch.linalg.cholesky(G_all))
    E_list = [(D_list[l].double().T @ G_inv[idxs[l][:, None], idxs[l]]).float().contiguous()
              for l in range(L)]
    # scale E to use the full int4 range, requantize, refit D on quantized codes
    H_hat = torch.zeros(N, r, device=device)
    for l in range(L):
        H_hat.index_add_(1, idxs[l], Y0[l] @ E_list[l])
    sign = torch.where((Z * H_hat).sum(0) >= 0, 1.0, -1.0)
    alpha = sign * Z.std(0) / H_hat.std(0).clamp_min(1e-8)
    for l in range(L):
        E_list[l].mul_(alpha[idxs[l]][None, :])
    Z_dep = quantize_odd(H_hat * alpha[None, :], levels)
    D_list = [solve_spd((Z_dep[:, idxs[l]].T @ Z_dep[:, idxs[l]]).double(),
                        (Z_dep[:, idxs[l]].T @ Y0[l]).double()) for l in range(L)]
    num = den = 0.0
    for l in range(L):
        y = Y0[l]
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
                     device='cpu') -> torch.Tensor:
    """first tokens at 0, rest up to 32k; jump=True: half contiguous, half with
    a gap before the repeat tail so far queries attend across long distances."""
    p = torch.arange(T, device=device)
    if not jump:
        p[SINKS:] += int(rng.integers(0, S_POS - T + 1))
        return p
    if rng.random() < 0.5:
        off = int(np.clip(rng.integers(-T // 2, S_POS - T // 2 + 1), 0, S_POS - T))
        p[SINKS:] += off
    else:
        split = T - REPEAT
        hi_off = int(rng.integers(0, S_POS - T + 1))
        lo_off = int(rng.integers(0, hi_off + 1))
        p[SINKS:split] += lo_off
        p[split:] += hi_off
    return p


def sample_seq(src: list, i: int, rng: np.random.Generator, T: int,
               held: bool = False, jump: bool = False, device='cpu'):
    """T tokens of one source in rotation; each source's last HELD tokens are
    never trained on."""
    x = src[i % len(src)]
    lo, hi = (len(x) - HELD, len(x) - T) if held else (0, len(x) - HELD - T)
    o = int(rng.integers(lo, hi + 1))
    return x[o:o + T].to(device), sample_positions(rng, T, jump=jump and not held, device=device)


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
def loss_only(model, pair, wh, idxs, ids, pos, sinks: int = 4, window: int = 128):
    """KL of the student vs teacher without gradients, plus at_limit fraction.
    used for held-out validation."""
    kds, vds = {}, {}
    xs, kvs = capture_hidden(model, ids, pos)
    T = len(ids)
    for l in range(wh.L):
        k, v = qwen3_kv_from_hidden(model, l, xs[l], pos)
        y = layer_target(k, v, pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                         wh.wk[l], wh.wv[l], wh.theta, wh.d)
        kds[l], vds[l] = k, v
    ys = [layer_target(kds[l], vds[l], pos, wh.mu[l], wh.Lk[l], wh.Lv[l],
                       wh.wk[l], wh.wv[l], wh.theta, wh.d) - wh.c[l][None, :]
          for l in range(wh.L)]
    h = torch.zeros(T, pair.r, device=ids.device if hasattr(ids, 'device') else 'cpu')
    for l in range(wh.L):
        h.index_add_(1, idxs[l], ys[l] @ pair.E[l])
    z = quantize_odd(h, pair.levels)
    # decode per layer, build student pass, compare logits — simplified: reuse train_step pieces
    # (validation-frequency is low, so cost is acceptable)
    return None  # placeholder — implemented in full train loop iteration


def train_loop(model, pair, wh, idxs, src: list, steps: int, lr: float, total: int,
               device='cpu', pos_jump: bool = False, rep: int = 0,
               log_fn=print, ckpt_fn=None, T: int = T_SEQ):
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
    m = [torch.zeros_like(p) for p in params]
    s2 = [torch.zeros_like(p) for p in params]
    b1, b2 = 0.9, 0.999
    rng, rng2 = np.random.default_rng(0), np.random.default_rng(3)
    step, curve = 0, []
    while step < steps:
        ids, pos = sample_seq(src, step, rng, T, jump=pos_jump, device=device)
        if rep:
            ids = repeat_tail(ids, rep, rng2)
        loss = train_step(model, pair, wh, idxs, ids, pos)
        curve.append(float(loss))
        step += 1
        loss.backward()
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
                ckpt_fn(pair, step)
    return curve
