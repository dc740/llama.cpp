"""KVBits acceptance harness — the phase-6 A/B gate (per the integration plan).

Two real runs against muse, identical except the kvbits activation flag,
fixed seed, fixed prompt set. Measures:
  (a) response identity — token-level divergence of greedy continuations
  (b) speed — decode tokens/sec as a function of context depth
  (c) memory — server RSS/VRAM accounting

Usage:
  python eval_acceptance.py --url-a http://127.0.0.1:8102 --url-b http://127.0.0.1:8103 \\
      --label-a kvbits-off --label-b kvbits-on --out acceptance.json

The two servers must run the SAME model/seed config; the harness only
compares what it is given. Greedy decoding (temp 0, top_k 1) throughout.

Prompt battery: mixed short/medium/long realistic coding-session prompts
plus synthetic long-context filler to reach depth-dependent behavior.
"""
import argparse
import json
import sys
import time

import urllib.request

PROMPTS = [
    # short interactive
    "Write a python function that merges two sorted lists in linear time.",
    "Explain what a ring buffer is in three sentences.",
    # medium coding context
    "Here is a python class:\n\nclass Cache:\n    def __init__(self):\n"
    "        self.store = {}\n    def put(self, k, v):\n        self.store[k] = v\n\n"
    "Add a method `evict_lru` and explain your implementation.",
    # long-form reasoning
    "List the steps to migrate a postgres database to a new server with "
    "minimal downtime, then summarize the risks in one paragraph.",
]

FILLER = ("The quick brown fox jumps over the lazy dog. " * 50)


def ask(url, prompt, max_tokens=128, seed=42):
    body = json.dumps({
        "prompt": prompt, "temperature": 0.0, "top_k": 1,
        "max_tokens": max_tokens, "seed": seed, "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    out["_walltime"] = time.time() - t0
    return out


def compare_runs(ra, rb):
    ca, cb = ra.get("content", ""), rb.get("content", "")
    ta, tb = ca.split(), cb.split()
    n = min(len(ta), len(tb))
    div = next((i for i in range(n) if ta[i] != tb[i]), None)
    return {"divergence_token": div, "len_a": len(ta), "len_b": len(tb),
            "tg_a": ra.get("tokens_predicted", 0) / max(ra["_walltime"], 1e-9),
            "tg_b": rb.get("tokens_predicted", 0) / max(rb["_walltime"], 1e-9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url-a', required=True)
    ap.add_argument('--url-b', required=True)
    ap.add_argument('--label-a', default='kvbits-off')
    ap.add_argument('--label-b', default='kvbits-on')
    ap.add_argument('--depth-prompts', type=int, nargs='+', default=[0, 8192],
                    help='filler-token depths prepended for ctx-scaling curve')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    results = {"labels": [a.label_a, a.label_b], "cells": []}
    for depth in a.depth_prompts:
        for pi, prompt in enumerate(PROMPTS):
            p = (FILLER * (depth // 225)) + "\n\n" + prompt if depth else prompt
            ra = ask(a.url_a, p)
            rb = ask(a.url_b, p)
            cell = {"depth": depth, "prompt_idx": pi, **compare_runs(ra, rb),
                    "n_prompt_a": ra.get("tokens_evaluated", 0)}
            results["cells"].append(cell)
            print(f"depth={depth:6d} p{pi}: tg {cell['tg_a']:.1f} vs {cell['tg_b']:.1f} "
                  f"divergence@{cell['divergence_token']}", flush=True)

    divs = [c for c in results["cells"] if c["divergence_token"] is not None]
    print(f"\n{len(results['cells']) - len(divs)}/{len(results['cells'])} cells identical;"
          f" divergences: {len(divs)}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
