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
        scale = levels - 1  # 15
        z = torch.clamp(torch.round((h + 1) / 2) * 2 - 1, -scale, scale)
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
