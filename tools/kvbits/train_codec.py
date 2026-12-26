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
    o = F.scaled_dot_product_attention(qh4, kh4, vh4, is_causal=True,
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
