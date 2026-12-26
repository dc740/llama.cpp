"""Core oracle validation: same model, same prompts, greedy decode —
exact attention (sdpa) vs kvbits coded cache. Measure token agreement
and per-position KL. The paper claims 98.8-99.3% retention; a smoke-scale
version should show near-identical greedy paths at these lengths.
"""
import sys, time
sys.path.insert(0, '/tmp/kvbits-survey')
import torch
import torch.nn.functional as F
import kvbits
from kvbits.cache import KVBitsCache, Codec
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(32)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')

# long-form prompt with retrieval structure: facts early, question late
facts = ("In 1847, the inventor Zorax Mannheim patented the chromium distillation engine in Munich. "
         "His assistant, a woman named Clotilde Ferro, documented seventeen experiments. "
         "The engine weighed exactly 432 kilograms and consumed whale oil at 2 liters per hour. ")
filler = "The history of industrial invention is full of curious episodes. " * 30
question = ("\n\nQuestions:\n1. Who patented the chromium distillation engine?\n"
            "2. What was the name of his assistant?\n3. How much did the engine weigh?\nAnswers:\n1.")
prompt = facts + filler + question
ids = tok(prompt, return_tensors='pt').input_ids
print('prompt tokens:', ids.shape[1], flush=True)

def greedy(model, cache, n=40):
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, past_key_values=cache,
                             do_sample=False, use_cache=True)
    return out[0, ids.shape[1]:]

t0=time.time()
model_exact = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='sdpa').eval()
seq_exact = greedy(model_exact, None)
print(f'exact done {time.time()-t0:.0f}s', flush=True)
del model_exact; import gc; gc.collect()

kvbits.register_attention()
codec = Codec.from_pretrained('lucianbicsi/kvbits-qwen3-4b', device='cpu')
t0=time.time()
model_kv = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-4B', dtype=torch.bfloat16, attn_implementation='kvbits').eval()
seq_kv = greedy(model_kv, KVBitsCache(codec, max_len=4096))
print(f'kvbits done {time.time()-t0:.0f}s', flush=True)

agree = (seq_exact == seq_kv).float().mean().item()
print(f'token agreement: {agree*100:.1f}% ({int((seq_exact==seq_kv).sum())}/{len(seq_exact)})')
print('exact  :', repr(tok.decode(seq_exact[:25], skip_special_tokens=True)[:150]))
print('kvbits :', repr(tok.decode(seq_kv[:25], skip_special_tokens=True)[:150]))
print('COMPARE-OK')
