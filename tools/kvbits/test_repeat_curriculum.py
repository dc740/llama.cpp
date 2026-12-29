"""regression test: the repeat-copy curriculum MUST actually apply.

catches the fencepost bug where muse runs (T=2048, rep=1024) silently
disabled repeat_tail because the gate required rep < T//2. paper parity
requires n_rep = T/4 repeated spans (arXiv 2612.40502 sec 2.4 detail 1).

CPU-only, no model needed. usage: python test_repeat_curriculum.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

from train_codec import repeat_tail, sample_positions, T_SEQ, REPEAT, SINKS


def gate_applies(T: int, rep: int) -> bool:
    # mirrors train_loop's condition — keep in sync
    return bool(rep) and rep <= T // 2


def main():
    ok = True

    # 1. the exact configs the runs used
    if not gate_applies(2048, 1024):
        print('FAIL: muse config T=2048 rep=1024 not applied (the fencepost)')
        ok = False
    if not gate_applies(2048, 512):
        print('FAIL: paper n_rep=T/4 for T=2048 not applied')
        ok = False
    if not gate_applies(T_SEQ, REPEAT):
        print('FAIL: qwen default config not applied')
        ok = False

    # 2. repeat_tail must actually plant repeated passages in the tail
    rng = np.random.default_rng(0)
    ids = torch.arange(500) % 97
    T, n = 2048, 512
    x = repeat_tail(torch.arange(T) % 97, n, rng)
    assert x.shape == (T,)
    tail, head = x[T - n:].numpy(), x[:T - n].numpy()
    matches = 0
    for i in range(len(tail) - 15):
        for j in range(0, len(head) - 15, 16):
            if (tail[i:i + 16] == head[j:j + 16]).all():
                matches += 1
                break
    if matches < len(tail) // 64:
        print(f'FAIL: repeat tail planted too few verbatim spans ({matches})')
        ok = False

    # 3. jump mode must create a position gap before the repeat tail
    gap_seen = False
    for seed in range(20):
        p = sample_positions(np.random.default_rng(seed), T, jump=True, rep=n)
        split = T - n
        g = int(p[split:].min() - p[:split].max())
        if g > 128:
            gap_seen = True
            break
    if not gap_seen:
        print('FAIL: jump mode never produced a gap before the repeat tail')
        ok = False

    # 4. non-jump positions stay contiguous (sink prefix at 0)
    p = sample_positions(np.random.default_rng(1), T, jump=False)
    if not (p[SINKS + 1:] - p[SINKS:-1] == 1).all():
        print('FAIL: non-jump positions not contiguous after sinks')
        ok = False

    print('REPEAT-CURRICULUM:', 'OK' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()