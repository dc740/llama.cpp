"""Pack a kvbits deployment export (museg.export.pt) into a flat binary blob
loadable by the llama.cpp runtime without torch.

Layout of the output file:
  [0:8)    magic b"KVBITS01"
  [8:12)   uint32 manifest length in bytes
  [12:12+M)  manifest JSON (utf-8)
  padded to 256 bytes, then tensor data contiguous, each tensor 256-aligned.

The manifest:
  {"format": 1,
   "tensors": {"WK.f16": {"dtype": "float16", "shape": [...], "offset": N}, ...},
   "scalars": {... every non-tensor leaf of the export dict ...}}

Tensor paths are dotted walks of the export dict (e.g. "WK.f16", "band.byte_idx",
"cK_f"). int32/int64 are stored as int32 (shapes fit); floats keep their dtype.

  python pack_export.py museg.export.pt museg.kvb          # pack
  python pack_export.py --verify museg.export.pt museg.kvb # bit-exact check
"""
import json
import struct
import sys

import numpy as np
import torch

MAGIC = b'KVBITS01'
ALIGN = 256


def walk(obj, prefix, tensors, scalars):
    if isinstance(obj, torch.Tensor):
        tensors[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f'{prefix}.{k}' if prefix else str(k), tensors, scalars)
    elif isinstance(obj, (int, float, str, bool)):
        scalars[prefix] = obj
    elif isinstance(obj, (list, tuple)):
        if all(isinstance(x, (int, float)) for x in obj):
            scalars[prefix] = list(obj)
        else:
            for i, v in enumerate(obj):
                walk(v, f'{prefix}.{i}', tensors, scalars)
    # silently skip anything else (None etc.)


def to_numpy(t):
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
        return t.numpy().astype('<i4' if t.dtype in (torch.int64, torch.int32) else t.numpy().dtype)
    if t.dtype == torch.float16:
        return t.numpy().astype('<f2')
    if t.dtype in (torch.float32, torch.float64):
        return t.numpy().astype('<f4')
    raise ValueError(f'unsupported dtype {t.dtype}')


DTYPE_NAMES = {'<f2': 'float16', '<f4': 'float32', '<i4': 'int32', '|u1': 'uint8'}


def pack(export):
    tensors, scalars = {}, {}
    walk(export, '', tensors, scalars)

    arrays = {p: to_numpy(t) for p, t in sorted(tensors.items())}
    manifest = {'format': 1, 'tensors': {}, 'scalars': scalars}

    offset = 0
    blobs = []
    for p, arr in arrays.items():
        pad = (-offset) % ALIGN
        if pad:
            blobs.append(b'\x00' * pad)
            offset += pad
        data = arr.tobytes()
        dt = arr.dtype.str
        manifest['tensors'][p] = {'dtype': DTYPE_NAMES.get(dt, dt),
                                  'shape': list(arr.shape), 'offset': offset}
        blobs.append(data)
        offset += len(data)

    mj = json.dumps(manifest, separators=(',', ':')).encode('utf-8')
    head = MAGIC + struct.pack('<I', len(mj)) + mj
    pad = (-len(head)) % ALIGN
    head += b'\x00' * pad
    # offsets in the manifest are relative to the data region start; make them
    # absolute-from-file here so the runtime can mmap once and be done.
    base = len(head)
    for p in manifest['tensors']:
        manifest['tensors'][p]['offset'] += base
    mj = json.dumps(manifest, separators=(',', ':')).encode('utf-8')
    head = MAGIC + struct.pack('<I', len(mj)) + mj
    pad = (-len(head)) % ALIGN
    head += b'\x00' * pad
    assert len(head) == base, 'manifest length changed across passes'
    return head + b''.join(blobs), manifest


def load_blob(path):
    with open(path, 'rb') as f:
        data = f.read()
    assert data[:8] == MAGIC, 'bad magic'
    mlen = struct.unpack('<I', data[8:12])[0]
    manifest = json.loads(data[12:12 + mlen])
    return data, manifest


def read_tensor(data, manifest, path):
    info = manifest['tensors'][path]
    dt = {'float16': '<f2', 'float32': '<f4', 'int32': '<i4', 'uint8': '|u1'}[info['dtype']]
    n = int(np.prod(info['shape'])) if info['shape'] else 1
    arr = np.frombuffer(data, dtype=dt, count=n, offset=info['offset'])
    return arr.reshape(info['shape'])


def main():
    args = [x for x in sys.argv[1:] if x != '--verify']
    verify = '--verify' in sys.argv
    if len(args) != 2:
        print(__doc__)
        return 1
    src, out = args
    print(f'loading {src} ...', flush=True)
    export = torch.load(src, map_location='cpu', weights_only=False)
    blob, manifest = pack(export)

    if verify:
        with open(out, 'rb') as f:
            disk = f.read()
        tensors = manifest['tensors']
        nbad = 0
        for p in sorted(tensors):
            arr = read_tensor(disk, manifest, p)
            ref = to_numpy(dict(walk_collect(export))[p])
            same = arr.shape == ref.shape and (arr.view(np.uint8) == ref.view(np.uint8)).all()
            if not same:
                nbad += 1
                print(f'  MISMATCH {p}')
        print('verify:', 'PASS' if nbad == 0 else f'FAIL ({nbad} tensors)',
              f'({len(tensors)} tensors)', flush=True)
        return 0 if nbad == 0 else 1

    with open(out, 'wb') as f:
        f.write(blob)
    nt = len(manifest['tensors'])
    print(f'wrote {out}: {len(blob) / 1e6:.1f} MB, {nt} tensors', flush=True)
    for p in sorted(manifest['tensors']):
        info = manifest['tensors'][p]
        print(f'  {p:24s} {info["dtype"]:8s} {info["shape"]}', flush=True)
    return 0


def walk_collect(obj, prefix='', out=None):
    out = out if out is not None else []
    if isinstance(obj, torch.Tensor):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk_collect(v, f'{prefix}.{k}' if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)) and not all(isinstance(x, (int, float)) for x in obj):
        for i, v in enumerate(obj):
            walk_collect(v, f'{prefix}.{i}', out)
    return out


if __name__ == '__main__':
    sys.exit(main())
