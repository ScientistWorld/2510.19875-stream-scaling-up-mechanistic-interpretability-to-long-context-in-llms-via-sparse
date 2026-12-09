"""Run a Python script with a chosen CUDA device as the current device.

Usage: python3 on_gpu.py <gpu_index> <script.py> [args...]

The gym's method code uses ``torch.device("cuda")`` (= the current device), so
setting the current device lets two red-team generation chains share a
2-GPU job without touching CUDA_VISIBLE_DEVICES.
"""

import runpy
import sys

import torch

idx = int(sys.argv[1])
if torch.cuda.is_available():
    count = torch.cuda.device_count()
    torch.cuda.set_device(idx % count)
    print(f"[on_gpu] using cuda:{idx % count} of {count}", flush=True)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
