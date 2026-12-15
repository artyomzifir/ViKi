#!/usr/bin/env bash
# docker_smoke_gpu.sh — report what the gpu-runtime/gpu-test image can see.
#
# This is an availability probe, not a CUDA-execution gate: it imports torch,
# SAM 2, gsplat and Warp and prints the devices/providers they report. It does
# not run an inference, a kernel or a render. Run the real GPU checks through
# `docker compose run --rm test-gpu` and the scene stages.
set -euo pipefail
cd "$(dirname "$0")/.."

exec docker compose run --rm -T --entrypoint python3 test-gpu -c '
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
import torchvision, gsplat
print("torchvision", torchvision.__version__)
print("gsplat", gsplat.__version__)
import sam2, warp
print("sam2", getattr(sam2, "__version__", "unknown"))
print("warp", warp.__version__)
'
