"""generation-quality validation for a trained codec checkpoint.
the decisive phase-gate test: does inference THROUGH the codec produce
coherent text and correct long-range retrieval, vs exact attention?

uses the oracle's Codec/KVBitsCache path with OUR exported artifact —
validates both the artifact and real decode mechanics in one shot.

usage: python validate_generation.py --exported runs/sector1536-exported.pt
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exported', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3-4B')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--oracle-path', default='/tmp/kvbits-survey')
    a = ap.parse_args()

    sys.path.insert(0, a.oracle_path)
    import kvbits
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kvbits.register_attention()
    codec = kvbits.Codec.load(a.exported, device=a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16,
        attn_implementation='kvbits').to(a.device).eval()

    # test 1: coherence — greedy continuation of a factual prompt
    prompt = 'The capital of France is Paris. The capital of Japan is'
    ids = tok(prompt, return_tensors='pt').input_ids.to(a.device)
    cache = kvbits.KVBitsCache(codec, max_len=4096)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=40, do_sample=False,
                             past_key_values=cache)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    coherent = 'tokyo' in text.lower()
    print(f'coherence: {"PASS" if coherent else "FAIL"} — continuation: {text[:120]!r}',
          flush=True)

    # test 2: long-range retrieval through the compressed cache.
    # needle in a filler haystack past the 128-token exact window —
    # forces retrieval through decoded codes, not exact memory.
    needle = 'The secret password is XJ9-purple-42.'
    filler = ('The quick brown fox jumps over the lazy dog. '
              'A stitch in time saves nine. ') * 60
    question = ' What is the secret password? Answer with just the password.'
    full = needle + ' ' + filler + question
    ids = tok(full, return_tensors='pt').input_ids.to(a.device)
    print(f'retrieval prompt length: {ids.shape[1]} tokens', flush=True)
    cache = kvbits.KVBitsCache(codec, max_len=8192)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=20, do_sample=False,
                             past_key_values=cache)
    ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    retrieved = 'XJ9' in ans and 'purple' in ans
    print(f'retrieval: {"PASS" if retrieved else "FAIL"} — answer: {ans[:80]!r}',
          flush=True)

    print('GEN-VALIDATION-DONE', flush=True)
    sys.exit(0 if (coherent and retrieved) else 1)


if __name__ == '__main__':
    main()
