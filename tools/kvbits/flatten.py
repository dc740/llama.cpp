"""Emit manifest.flat (trivially parseable) from manifest.json — the C++
harness reads only the flat file. Run once per capture dir, or capture.py
regenerates it. Format:
  codec H_q H_kv d r_layer theta
  layer L g2 s2
  cap TAG layer n_coded
  ten TAG KIND FILE shape... dtype
"""
import sys, os, json

capdir = sys.argv[1]
with open(os.path.join(capdir, 'manifest.json')) as f:
    man = json.load(f)
out = []
cm = man['codec']
out.append(f"codec {cm['H_q']} {cm['H_kv']} {cm['d']} {cm['r_layer']} {cm['theta']}")
for li, lc in cm['layers'].items():
    out.append(f"layer {li} {lc['g2']} {lc['s2']}")
    for name, t in lc['tensors'].items():
        out.append(f"cten {li} {name} {t['file']} {'_'.join(map(str, t['shape']))} {t['dtype']}")
for cap in man['captures']:
    out.append(f"cap {cap['tag']} {cap['layer']} {cap['n_coded']}")
    for kind, t in cap['tensors'].items():
        out.append(f"ten {cap['tag']} {kind} {t['file']} {'_'.join(map(str, t['shape']))} {t['dtype']}")
with open(os.path.join(capdir, 'manifest.flat'), 'w') as f:
    f.write('\n'.join(out) + '\n')
print('flattened', capdir)
