# docker/Dockerfile
FROM ubuntu:22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PYTHONNOUSERSITE=1

# ── System deps ───────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl wget ca-certificates gnupg2 apt-transport-https \
    git \
    libusb-1.0-0 libgl1 libglib2.0-0 \
    libgl1-mesa-dri mesa-vulkan-drivers \
    libgles2-mesa \
    libegl1-mesa \
    libglvnd0 \
    python3 python3-pip \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Intel RealSense SDK ───────────────────────────────────────────────────────
# Source: https://github.com/realsenseai/librealsense/blob/master/doc/distribution_linux.md
# The repo tracks the newest release, so an unpinned install silently moved the
# SDK from 2.58.4 to 2.59.2 and changed the capture stack. The version is pinned
# to the one the working images report via `dpkg-query`; bump it deliberately.
ARG LIBREALSENSE2_VERSION=2.58.4-0~realsense.19926
RUN mkdir -p /etc/apt/keyrings && \
    curl -sSf https://librealsense.realsenseai.com/Debian/librealsenseai.asc \
        | gpg --dearmor | tee /etc/apt/keyrings/librealsenseai.gpg > /dev/null && \
    echo "deb [signed-by=/etc/apt/keyrings/librealsenseai.gpg] https://librealsense.realsenseai.com/Debian/apt-repo jammy main" \
        | tee /etc/apt/sources.list.d/librealsense.list && \
    apt-get update && apt-get install -y --no-install-recommends \
        librealsense2=${LIBREALSENSE2_VERSION} \
        librealsense2-dev=${LIBREALSENSE2_VERSION} \
    && rm -rf /var/lib/apt/lists/*

# ── Azure Kinect SDK (libk4a + k4a-tools) ────────────────────────────────────
# k4a-tools carries `k4arecorder`, the vendor capture binary. It is retained
# for raw-MKV diagnostics, not as a workaround: two Kinects now capture through
# ViKi with one independent xHCI controller per camera (see bugs.md row 1).
# k4a-tools wants libsoundio1 for the microphone array; 24.04 dropped it, so
# it comes from the Ubuntu universe pool. The recorder will not load without
# the .so even when audio is never recorded.
# Packages only exist for ubuntu/18.04 on Microsoft's repo.
# EULA must be pre-accepted via debconf for non-interactive install.
# Source: https://github.com/microsoft/Azure-Kinect-Sensor-SDK/issues/1190
RUN echo 'libk4a1.4 libk4a1.4/accepted-eula-hash string 0f5d5c5de396e4fee4c0753a21fee0c1ed726cf0316204edda484f08cb266d76' \
        | debconf-set-selections && \
    echo 'libk4a1.4 libk4a1.4/accept-eula boolean true' \
        | debconf-set-selections && \
    wget -qO /tmp/libk4a.deb \
        https://packages.microsoft.com/ubuntu/18.04/prod/pool/main/libk/libk4a1.4/libk4a1.4_1.4.1_amd64.deb && \
    wget -qO /tmp/libk4a-dev.deb \
        https://packages.microsoft.com/ubuntu/18.04/prod/pool/main/libk/libk4a1.4-dev/libk4a1.4-dev_1.4.1_amd64.deb && \
    wget -qO /tmp/k4a-tools.deb \
        https://packages.microsoft.com/ubuntu/18.04/prod/pool/main/k/k4a-tools/k4a-tools_1.4.1_amd64.deb && \
    wget -qO /tmp/libsoundio1.deb \
        http://archive.ubuntu.com/ubuntu/pool/universe/libs/libsoundio/libsoundio1_1.1.0-1_amd64.deb && \
    apt-get update && apt-get install -y --no-install-recommends \
        /tmp/libk4a.deb /tmp/libk4a-dev.deb /tmp/libsoundio1.deb /tmp/k4a-tools.deb && \
    rm -f /tmp/libk4a*.deb /tmp/k4a-tools.deb /tmp/libsoundio1.deb && \
    rm -rf /var/lib/apt/lists/*

# ── Python deps ───────────────────────────────────────────────────────────────
# No pyk4a — we use our own ctypes wrapper over libk4a.so
WORKDIR /app

# Checked-in constraints carry the exact versions of the pre-M1.2 images (see
# docker/README.md). Every project dependency install below is constrained by
# one of them, and pip-compile resolves against the checked-in file instead of
# quietly picking the latest release. Build tooling itself (pip-tools, build,
# setuptools, wheel) is intentionally not constrained.
COPY pyproject.toml .
COPY docker/constraints-runtime.txt docker/constraints-gpu.txt docker/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install pip-tools typing_extensions && \
    pip-compile --constraint docker/constraints-runtime.txt \
        pyproject.toml -o requirements.txt && \
    pip install -c docker/constraints-runtime.txt -r requirements.txt

# The source tree is never baked into the image: docker-compose.yml bind-mounts
# ./viki -> /app/viki at runtime and PYTHONPATH=/app makes it importable. We only
# install an editable link (the stub package dir is enough) so the `viki` console
# script and package metadata exist; the real modules come from the bind mount.
RUN mkdir -p viki && touch viki/__init__.py
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -c docker/constraints-runtime.txt -e .

# ── Perception backend: RTMPose-Hand via rtmlib on ONNX Runtime (CUDA) ────────
# rtmlib hard-depends on opencv-python, which would fight the
# opencv-python-headless pinned in pyproject.toml — install it without deps and
# bring its real needs (onnxruntime-gpu, tqdm; cv2 comes from headless) explicitly.
#
# GPU: onnxruntime-gpu ships CUDA 12 wheels (sm_120 / Blackwell OK) and the
# nvidia-*-cu12 runtime wheels carry the CUDA/cuDNN .so files, so no CUDA base
# image. The driver is injected by nvidia-container-toolkit (`gpus: all`).
# `onnx` is for _pick_device()'s CUDA-EP probe session.
#
# CRITICAL: libonnxruntime_providers_cuda.so links libcublas.so.12 / libcudnn.so.9
# / libcudart.so.12 etc. by SONAME, and the nvidia wheels drop those under
# site-packages/nvidia/*/lib which is NOT on the default loader path — without
# the ldconfig entry below the CUDA EP fails to load and ORT *silently* falls
# back to CPU. (rtmpose.py also calls onnxruntime.preload_dlls() as a backstop.)
# The runtime constraints pin these wheels to the CUDA 12.9 set the runtime
# image was validated with; the GPU stage overrides them with the CUDA 12.8
# set Torch 2.8.0+cu128 requires.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c docker/constraints-runtime.txt \
        "onnxruntime-gpu>=1.22" "tqdm>=4.66" onnx \
        nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cublas-cu12 \
        nvidia-cufft-cu12 nvidia-curand-cu12 && \
    pip install --no-deps -c docker/constraints-runtime.txt rtmlib && \
    ls -d /usr/local/lib/python3.*/dist-packages/nvidia/*/lib \
        > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig

# ── Entrypoint ────────────────────────────────────────────────────────────────
COPY docker/entrypoint.sh /app/docker/entrypoint.sh
RUN chmod +x /app/docker/entrypoint.sh

# ── Runtime ───────────────────────────────────────────────────────────────────
# API, UI, live camera preview/capture, CPU pipeline stages and the CPU CUDA
# ONNX Runtime provider. PyTorch is deliberately absent so this image stays
# small; segmentation/reconstruction live in gpu-runtime below.
FROM base AS runtime
CMD ["/bin/bash"]

# ── Test ──────────────────────────────────────────────────────────────────────
# "-e" keeps the project a link to the (bind-mounted) tree, not a copy in
# site-packages; "[dev]" adds pytest. Runtime deps are already satisfied from
# requirements.txt above, so this resolves from cache. Never a parent of a
# runtime target.
FROM runtime AS test
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c docker/constraints-runtime.txt -e ".[dev]"
CMD ["/bin/bash"]

# ── GPU runtime ───────────────────────────────────────────────────────────────
# Scene perception (SAM 2.1, LaMa restoration), gsplat reconstruction and the
# experimental simulator stack all share this CUDA image. Kept out of
# runtime/test: these wheels are several GB.
#
# CUDA 12.8 is required for the host's Blackwell (sm_120) GPU; Torch 2.8.0 /
# torchvision 0.23.0 are the audited anchors and must not drift. SAM 2 is
# pinned to an audited upstream commit instead of following mutable `main`,
# and installed exactly once here (the previous scene and SAM images each
# repeated it). nvcc and Python.h are present because torch's JIT extensions
# (gsplat, Warp) compile CUDA kernels on first use.
FROM runtime AS gpu-runtime
# The NVIDIA 12.8 repo receives point releases. torch's JIT extensions (gsplat,
# Warp) compile against these headers, so the toolkit is pinned to the versions
# the working GPU images report via `dpkg-query` instead of tracking the repo.
ARG CUDA_NVCC_VERSION=12.8.93-1
ARG CUDA_CUDART_DEV_VERSION=12.8.90-1
RUN curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvcc-12-8=${CUDA_NVCC_VERSION} \
        cuda-cudart-dev-12-8=${CUDA_CUDART_DEV_VERSION} \
        python3-dev \
    && rm -rf /var/lib/apt/lists/*
ENV CUDA_HOME=/usr/local/cuda-12.8 \
    PATH=/usr/local/cuda-12.8/bin:${PATH} \
    MAX_JOBS=2

ARG SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
# Torch keeps its own compatible CUDA wheel set: the nvidia-*-cu12 versions in
# constraints-gpu.txt are the 12.8 set that torch 2.8.0+cu128 requires and
# therefore differ from the runtime image's 12.9 set. Do not substitute the
# runtime pins here.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c docker/constraints-gpu.txt \
        --index-url https://download.pytorch.org/whl/cu128 \
        "torch==2.8.0" "torchvision==0.23.0" && \
    pip install -c docker/constraints-gpu.txt \
        "gsplat==1.5.3" "ninja==1.11.1.4" "plyfile==1.1.2" && \
    pip install -c docker/constraints-gpu.txt \
        "hydra-core==1.3.2" "iopath==0.1.10" "pillow>=9.4.0" \
        "diffusers==0.41.0" "transformers==5.20.2" "accelerate==1.12.0" \
        "peft==0.18.1" "huggingface-hub==1.33.0" "open3d-cpu==0.19.0" \
        "imageio-ffmpeg==0.6.0" "trimesh==4.7.4" "pycollada==0.9.2" \
        "warp-lang==1.10.1" && \
    SAM2_BUILD_CUDA=0 pip install --no-build-isolation --no-deps \
        "git+https://github.com/facebookresearch/sam2.git@${SAM2_COMMIT}"
CMD ["/bin/bash"]

# ── GPU test ──────────────────────────────────────────────────────────────────
# CUDA/backend smoke and integration checks on top of the exact GPU runtime.
FROM gpu-runtime AS gpu-test
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c docker/constraints-gpu.txt -e ".[dev]"
CMD ["/bin/bash"]

# ── Experimental ──────────────────────────────────────────────────────────────
# MuJoCo / Gymnasium / Stable-Baselines3 scripts. Explicitly separated from the
# supported pipeline; see experiments/README.md.
FROM gpu-runtime AS experimental
COPY experiments/requirements.txt /tmp/experiment-requirements.txt
RUN python3 -m pip install --no-cache-dir \
    -c docker/constraints-gpu.txt -r /tmp/experiment-requirements.txt
WORKDIR /app
ENV PYTHONPATH=/app
CMD ["/bin/bash"]

# ── Experimental test ─────────────────────────────────────────────────────────
FROM experimental AS experimental-test
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c docker/constraints-gpu.txt -e ".[dev]"
CMD ["/bin/bash"]
