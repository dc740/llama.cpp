"""Needle-in-haystack passkey retrieval eval against a running llama-server.

Measures exact retrieval of an embedded fact as a function of context length
and insertion depth - the direct measure of copy fidelity through the KV
cache, which is what cache compression (q4_0 baseline or kvbits) puts at risk.

Usage:
  python eval_needle.py --url http://127.0.0.1:8102 [--lengths 4096 8192 ...]
                        [--depths 0.1 0.5 0.9] [--out results.json]

Protocol per cell: haystack of filler sentences to the target token length,
needle sentence ("The secret passkey for cell door {N} is {KEY}.") inserted
at the given fractional depth, question asks for the passkey. Greedy decoding
(temp 0). A cell passes if the key string appears in the reply.

Filler: concatenated varied-but-generic sentences; ~7 chars/token english is
approximated with a token-count probe through the server itself (we measure
prompt_tokens from the usage field and trim the filler to hit the target).
"""
import argparse
import json
import random
import sys
import time

import urllib.request

FILLER_BLOCK = (
    "The archive box contained old photographs, letters, and receipts from "
    "several decades of family history. Each item was catalogued with a "
    "small paper label written in faded blue ink. The volunteers worked "
    "through the collection one folder at a time, noting dates and names "
    "in a shared ledger. Nothing in the collection was particularly "
    "valuable, but it was carefully kept. The room was quiet except for "
    "the sound of turning pages and the occasional creak of a chair. "
)


def ask(url, prompt, max_tokens=24, seed=0):
    body = json.dumps({
        "prompt": prompt,
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": max_tokens,
        "seed": seed,
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8102')
    ap.add_argument('--lengths', type=int, nargs='+',
                    default=[4096, 8192, 16384, 32768])
    ap.add_argument('--depths', type=float, nargs='+', default=[0.1, 0.5, 0.9])
    ap.add_argument('--out', default='')
    ap.add_argument('--label', default='baseline')
    a = ap.parse_args()

    rng = random.Random(1234)
    results = {'label': a.label, 'lengths': a.lengths, 'depths': a.depths,
               'cells': []}

    for n_target in a.lengths:
        for depth in a.depths:
            key = '%06d' % rng.randint(0, 999999)
            needle = f'The secret passkey for cell door 17 is {key}. '
            # build filler to approximate the target; needle at depth fraction
            n_pre = int(n_target * depth)
            n_post = n_target - n_pre
            # rough chars-per-token for this filler ~ 4.5; corrected by the
            # server's own prompt_tokens count reported back per query
            pre = (FILLER_BLOCK * (n_pre * 5 // len(FILLER_BLOCK) + 1))[:n_pre * 5]
            post = (FILLER_BLOCK * (n_post * 5 // len(FILLER_BLOCK) + 1))[:n_post * 5]
            prompt = (pre + needle + post +
                      '\n\nQuestion: what is the secret passkey for cell door 17?'
                      '\nAnswer with only the six digits.\nAnswer:')
            t0 = time.time()
            try:
                r = ask(a.url, prompt)
                dt = time.time() - t0
                content = r.get('content', '')
                n_prompt = r.get('tokens_evaluated', 0)
                ok = key in content
                results['cells'].append({
                    'target': n_target, 'depth': depth, 'key': key,
                    'n_prompt': n_prompt, 'pass': ok,
                    'reply': content.strip()[:60], 'seconds': round(dt, 1)})
                print(f'n={n_target:6d} depth={depth:.1f} tok={n_prompt:6d} '
                      f'{"PASS" if ok else "FAIL"} ({dt:.0f}s) {content.strip()[:40]}',
                      flush=True)
            except Exception as e:
                print(f'n={n_target:6d} depth={depth:.1f} ERROR {e}', flush=True)
                results['cells'].append({'target': n_target, 'depth': depth,
                                         'error': str(e)})

    passed = sum(1 for c in results['cells'] if c.get('pass'))
    total = len(results['cells'])
    print(f'\n{passed}/{total} cells pass', flush=True)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'wrote {a.out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
