"""Fleet KV-cache footprint inventory from GGUF metadata — pure arithmetic, no GPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gguf-py'))
from gguf import GGUFReader

def inventory(path):
    r = GGUFReader(path)
    def get(sfx, default=None):
        for f in r.fields.values():
            if f.name.endswith(sfx):
                try:
                    v = f.contents()
                except Exception:
                    v = None
                if v is not None:
                    return v.decode() if isinstance(v, bytes) else v
                # list-valued fields (rare for scalars we want)
                try:
                    return f.parts[f.data[0]].tolist()
                except Exception:
                    return default
        return default
    arch = get('general.architecture', '?')
    n_layer = int(get('.block_count', 0) or 0)
    n_head_kv = get('attention.head_count_kv', 0) or 0
    n_head = get('attention.head_count', 0) or 0
    key_len = get('attention.key_length', 0) or get('attention.head_dim', 0) or 0
    n_head_kv = int(n_head_kv[0] if isinstance(n_head_kv, list) else n_head_kv)
    n_head = int(n_head[0] if isinstance(n_head, list) else n_head)
    key_len = int(key_len[0] if isinstance(key_len, list) else key_len)
    name = str(get('general.name', path.split('/')[-1]))
    bf16 = 2 * n_layer * n_head_kv * key_len * 2
    print(f"{name[:44]:44s} arch={str(arch)[:12]:12s} L={n_layer:3d} kvh={n_head_kv:2d} d={key_len:4d}  KV bf16: {bf16/1024:8.1f} KiB/tok  128k ctx: {bf16*128*1024/2**30:6.1f} GiB")

for p in sys.argv[1:]:
    try:
        inventory(p)
    except Exception as e:
        print(p.split('/')[-1][:40], 'ERR', str(e)[:60])
