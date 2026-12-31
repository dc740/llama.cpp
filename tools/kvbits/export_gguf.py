"""Convert a kvbits deployment export (museg.export.pt) into a GGUF shard
loadable by llama.cpp as an extra split alongside the model GGUF
(llama_model_load_from_splits). Tensor names carry a `kvbits.` prefix so
they cannot collide with model tensors.

Tensor contract (ggml dimension order, ne[0] = fastest-varying):
  per codec layer il (the real model layer id, e.g. 3, 7, ..., 51):
    kvbits.l{il}.wk       F16 [r_layer, d, H_kv]        folded W_K, [even|odd]
    kvbits.l{il}.wk_peak  F32 [H_kv]
    kvbits.l{il}.wv       F16 [d, r_layer, H_kv]        folded W_V, [even|odd]
    kvbits.l{il}.wv_peak  F32 [H_kv]
    kvbits.l{il}.ck       F32 [d, H_kv]                 cK_f
    kvbits.l{il}.cv       F32 [d, H_kv]                 cV_f
    kvbits.l{il}.mu       F32 [d, H_kv]                 whitening mean
    kvbits.l{il}.ef       F32 [r_layer, 2*H_kv*d]       whitening-folded encoder
    kvbits.l{il}.ef_peak  F32 [1]                       unit scale
    kvbits.l{il}.enc_bias F32 [r_layer]
    kvbits.l{il}.byte_idx I32 [r_layer/2]
    kvbits.l{il}.var_idx  I32 [r_layer]
    kvbits.l{il}.s2       I32 [1]
  global:
    kvbits.e_bias         F32 [r]

metadata keys: kvbits.model, kvbits.codec_layers (I32 array), kvbits.r,
kvbits.r_layer, kvbits.g, kvbits.levels, kvbits.sinks, kvbits.window,
kvbits.flush_block, kvbits.h_kv, kvbits.d, kvbits.source_step.

Verification: re-reads the shard with the in-tree gguf reader and compares
every tensor bit-exact against the torch source.

  python export_gguf.py museg.export.pt museg.kvbits.gguf
"""
import sys

import numpy as np
import torch

sys.path.insert(0, 'gguf-py')
import gguf  # noqa: E402


def np_of(t):
    return t.detach().cpu().numpy()


def ggml_shape(arr):
    # ggml ne[] order is fastest-first; numpy row-major bytes are unchanged,
    # so reversing the declared shape keeps the data layout contiguous-exact.
    return list(arr.shape)[::-1]


def add(w, name, arr):
    arr = np.ascontiguousarray(arr)
    w.add_tensor(name, arr, raw_shape=ggml_shape(arr))


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    src, out = sys.argv[1], sys.argv[2]
    print(f'loading {src} ...', flush=True)
    export = torch.load(src, map_location='cpu', weights_only=False)
    meta, band = export['meta'], export['band']
    codec = [int(x) for x in meta['codec_layers']]

    w = gguf.GGUFWriter(out, 'kvbits')
    w.add_string('kvbits.model', str(meta['model']))
    for key, mkey in (('r', 'r'), ('r_layer', 'r_layer'), ('g', 'g'),
                      ('levels', 'levels'), ('sinks', 'sinks'), ('window', 'window'),
                      ('flush_block', 'flush_block'), ('h_kv', 'H_kv'), ('d', 'd'),
                      ('source_step', 'source_step')):
        w.add_uint32(f'kvbits.{key}', int(meta[mkey]))
    w.add_key_value('kvbits.codec_layers', codec, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)

    n_written = 0
    for i, il in enumerate(codec):
        p = f'kvbits.l{il}'
        add(w, f'{p}.wk', export['WK']['f16'][i].detach().cpu().numpy())
        add(w, f'{p}.wk_peak', export['WK']['peak'][i].detach().cpu().numpy().astype(np.float32))
        add(w, f'{p}.wv', export['WV']['f16'][i].detach().cpu().numpy())
        add(w, f'{p}.wv_peak', export['WV']['peak'][i].detach().cpu().numpy().astype(np.float32))
        add(w, f'{p}.ck', export['cK_f'][i].detach().cpu().numpy())
        add(w, f'{p}.cv', export['cV_f'][i].detach().cpu().numpy())
        add(w, f'{p}.mu', export['mu'][i].detach().cpu().numpy())
        add(w, f'{p}.ef', export['E_f']['f32'][i].detach().cpu().numpy())
        add(w, f'{p}.ef_peak', np.ones(1, dtype=np.float32))
        add(w, f'{p}.enc_bias', export['enc_bias'][i].detach().cpu().numpy())
        add(w, f'{p}.byte_idx', band['byte_idx'][i].detach().cpu().numpy().astype(np.int32))
        add(w, f'{p}.var_idx', band['var_idx'][i].detach().cpu().numpy().astype(np.int32))
        add(w, f'{p}.s2', np.atleast_1d(band['s2'][i].detach().cpu().numpy()).astype(np.int32))
        n_written += 1
    add(w, 'kvbits.e_bias', export['e_bias'].detach().cpu().numpy())
    add(w, 'kvbits.codec_layers', np.array(codec, dtype=np.int32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f'wrote {out}: {n_written} codec layers + e_bias', flush=True)

    # verify: re-read with the in-tree reader, compare bit-exact
    reader = gguf.GGUFReader(out)
    nbad, nchk = 0, 0
    for rt in reader.tensors:
        name, data = rt.name, rt.data
        if not name.startswith('kvbits.'):
            continue
        nchk += 1
        # regenerate the reference bytes for this tensor
        ref = reference_bytes(export, band, codec, name)
        if ref is None or data.tobytes() != ref.tobytes():
            nbad += 1
            print(f'  MISMATCH {name}', flush=True)
    print(f'verify: {"PASS" if nbad == 0 else "FAIL"} ({nchk} tensors)', flush=True)
    return 0 if nbad == 0 else 1


def reference_bytes(export, band, codec, name):
    import numpy as np
    if name == 'kvbits.e_bias':
        return np.ascontiguousarray(export['e_bias'].detach().cpu().numpy())
    if name == 'kvbits.codec_layers':
        return np.array(codec, dtype=np.int32)
    parts = name.split('.')
    if len(parts) != 3 or not parts[1].startswith('l'):
        return None
    il = int(parts[1][1:])
    kind = parts[2]
    try:
        i = codec.index(il)
    except ValueError:
        return None
    table = {
        'wk': lambda: export['WK']['f16'][i].detach().cpu().numpy(),
        'wk_peak': lambda: export['WK']['peak'][i].detach().cpu().numpy().astype(np.float32),
        'wv': lambda: export['WV']['f16'][i].detach().cpu().numpy(),
        'wv_peak': lambda: export['WV']['peak'][i].detach().cpu().numpy().astype(np.float32),
        'ck': lambda: export['cK_f'][i].detach().cpu().numpy(),
        'cv': lambda: export['cV_f'][i].detach().cpu().numpy(),
        'mu': lambda: export['mu'][i].detach().cpu().numpy(),
        'ef': lambda: export['E_f']['f32'][i].detach().cpu().numpy(),
        'ef_peak': lambda: np.ones(1, dtype=np.float32),
        'enc_bias': lambda: export['enc_bias'][i].detach().cpu().numpy(),
        'byte_idx': lambda: band['byte_idx'][i].detach().cpu().numpy().astype(np.int32),
        'var_idx': lambda: band['var_idx'][i].detach().cpu().numpy().astype(np.int32),
        's2': lambda: np.atleast_1d(band['s2'][i].detach().cpu().numpy()).astype(np.int32),
    }
    if kind not in table:
        return None
    return np.ascontiguousarray(table[kind]())


if __name__ == '__main__':
    sys.exit(main())
