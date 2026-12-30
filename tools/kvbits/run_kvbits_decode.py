"""Build and run the Pascal kvbits decode kernel (tools/kvbits/harness/kvbits_decode.cu).

Runs on the GPU server INSIDE the pascal-cuda129-build:local container:
  python /work/kvbits-kernel/run_kvbits_decode.py --captures /captures

Steps:
  1. nvcc build (kernel + kvbits_ref.cpp linked in)
  2. validation: kernel vs the C++ reference on the frozen capture data
  3. bench: coded two-pass decode vs exact attention (cublas SGEMM baseline)
     at 8k/16k/32k tokens, qwen-captures and muse geometries
  4. torch SDPA fp32 exact-attention reference on the same GPU

All GPU work is single-stream and sequential; nothing else is launched.
"""
import argparse
import os
import subprocess
import sys


def sh(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def torch_sdpa_bench(device='cuda'):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(7)
    d = 128
    print('torch', torch.__version__, torch.cuda.get_device_name(0), flush=True)
    print('%-8s %-14s %-14s %-14s' % ('n', 'sdpa ms', 'sdpa us/tok', 'note'), flush=True)
    for n in (8192, 16384, 32768):
        q = torch.randn(1, 32, 1, d, device=device)
        k = torch.randn(1, 2, n, d, device=device).repeat_interleave(16, dim=1)
        v = torch.randn(1, 2, n, d, device=device).repeat_interleave(16, dim=1)
        scale = 1.0 / (d ** 0.5)
        with torch.no_grad():
            for _ in range(3):
                F.scaled_dot_product_attention(q, k, v, scale=scale)
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            for _ in range(20):
                F.scaled_dot_product_attention(q, k, v, scale=scale)
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1) / 20
        print('%-8d %-14.3f %-14.3f %-14s' % (n, ms, ms * 1000 / n, 'fp32'), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--captures', default='/captures')
    ap.add_argument('--build-dir', default='/tmp/kvbits-build')
    ap.add_argument('--skip-sdpa', action='store_true')
    a = ap.parse_args()

    os.makedirs(a.build_dir, exist_ok=True)
    sh('nvcc -O3 -arch=sm_61 -std=c++14 -Wno-deprecated-gpu-targets '
       f'{a.src}/harness/kvbits_decode.cu {a.src}/harness/kvbits_ref.cpp '
       f'-lcublas -o {a.build_dir}/kvbits_decode')

    print('== validation (captures) ==', flush=True)
    sh(f'{a.build_dir}/kvbits_decode {a.captures}')

    print('== bench (coded vs exact, cublas baseline) ==', flush=True)
    sh(f'{a.build_dir}/kvbits_decode bench')

    if not a.skip_sdpa:
        print('== torch SDPA fp32 reference ==', flush=True)
        torch_sdpa_bench()


if __name__ == '__main__':
    sys.exit(main())