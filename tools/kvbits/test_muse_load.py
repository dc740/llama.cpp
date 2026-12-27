"""muse teacher logistics test: can the 30B multimodal model load sharded
across multiple P40s in transformers, and can we reach the text tower?
read-only validation — no training. run inside container with GPUs."""
import os
os.environ['USE_HUB_KERNELS'] = 'NO'  # prebuilt hub kernels lack sm_61; use torch fallback
import sys, time
sys.path.insert(0, '/work')
import torch

print('loading muse sharded (device_map=auto across visible gpus)...', flush=True)
t0 = time.time()
from transformers import MuseGlimmerForConditionalGeneration
m = MuseGlimmerForConditionalGeneration.from_pretrained(
    ('/work/muse-hf' if os.path.exists('/work/muse-hf/config.json') else 'meta-models/Muse-Glimmer-1.5-30B'), torch_dtype=torch.bfloat16,
    device_map='auto', use_kernels=False)
print(f'loaded in {time.time()-t0:.0f}s', flush=True)

lm = m.model.language_model
print('text tower type:', type(lm).__name__, flush=True)
print('layers:', len(lm.layers), flush=True)
# device distribution
from collections import Counter
devs = Counter()
for name, p in lm.named_parameters():
    devs[str(p.device)] += 1
print('text param device distribution:', dict(devs), flush=True)

# layer types if exposed
cfg = m.config.text_config if hasattr(m.config, 'text_config') else m.config
lt = getattr(cfg, 'layer_types', None)
if lt:
    full = [i for i, t in enumerate(lt) if t == 'full_attention']
    print('full attention layers:', full, flush=True)

# tiny forward smoke on text-only input
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('meta-models/Muse-Glimmer-1.5-30B')
ids = tok('The capital of France is', return_tensors='pt').input_ids
dev0 = next(lm.embed_tokens.parameters()).device
with torch.no_grad():
    out = m.language_model(ids.to(dev0)) if hasattr(m, 'language_model') else lm(ids.to(dev0))
print('forward smoke ok, hidden shape:', out.last_hidden_state.shape if hasattr(out, 'last_hidden_state') else '?', flush=True)
print('MUSE-LOAD-OK', flush=True)
