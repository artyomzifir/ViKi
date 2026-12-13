# Docker build inputs

`docker/Dockerfile` is the single definition of every ViKi image; see
[`AGENTS.md`](../AGENTS.md) for the stage map and the commands. This file records
the extra build inputs that are not the Dockerfile itself.

## System SDK and toolkit pins

APT packages that come from third-party repositories are version-pinned in the
Dockerfile, because those repositories do not keep old releases and an unpinned
`apt-get install` silently tracks the newest one. A real build showed the drift:
the RealSense repo had moved to `librealsense2=2.59.2` while the working images
report `2.58.4-0~realsense.19926`.

| package | pin | where |
|---|---|---|
| `librealsense2`, `librealsense2-dev` | `2.58.4-0~realsense.19926` | `ARG LIBREALSENSE2_VERSION` (base stage) |
| `libk4a1.4`, `libk4a1.4-dev`, `k4a-tools` | `1.4.1` | exact `.deb` URLs from Microsoft's 18.04 pool |
| `libsoundio1` | `1.1.0-1` | exact `.deb` URL from the Ubuntu universe pool |
| `cuda-nvcc-12-8` | `12.8.93-1` | `ARG CUDA_NVCC_VERSION` (gpu-runtime stage) |
| `cuda-cudart-dev-12-8` | `12.8.90-1` | `ARG CUDA_CUDART_DEV_VERSION` (gpu-runtime stage) |

The pins are the versions the accepted images report via `dpkg-query -W`; they
are deliberate build anchors, like the Torch/CUDA wheel anchors and the two
`nvidia-*` sets below. Bump a pin only with a recorded reason, and only one at
a time. The K4A and `libsoundio1` pins are the URLs themselves, so they need no
extra version argument.

No OS mass upgrade is implied: the base stays `ubuntu:22.04` and only the named
third-party packages are constrained.

## Python dependency constraints (M1.2)

| file | used by |
|---|---|
| `constraints-runtime.txt` | `base`/`runtime`/`test` pip commands, `pip-compile`, and the rtmlib / ONNX Runtime block |
| `constraints-gpu.txt` | `gpu-runtime`, `gpu-test`, `experimental`, `experimental-test` |

Every project dependency install is constrained by one of these files, and
`pip-compile` is run with `--constraint docker/constraints-runtime.txt`, so the
build resolves the **checked-in** versions instead of the newest releases. The
files are plain `pip` constraint syntax (`name==version`), one pin per line,
names normalised per PEP 503.

### Version provenance

These pins are observations, not a fresh resolution. The supervising agent saved
two snapshots of the pre-M1.2 images as JSON of
`{"python": ..., "distributions": [[name, version], ...]}`:

| snapshot | image it describes |
|---|---|
| `/tmp/viki-baseline-runtime-image.json` | the original `runtime` image, **without** the user-site packages |
| `/tmp/viki-baseline-gpu-effective.json` | the original GPU image **with** the user-site packages of the actual experiment environment |

`constraints-runtime.txt` is the runtime snapshot (112 distributions);
`constraints-gpu.txt` is the GPU snapshot (202 distributions). The GPU set is a
superset of the runtime set; its additional 90 distributions are the Scene/
LaMa/Warp stack plus packages that had been installed into the user site of the
GPU environment. Python is 3.10.12 in both. Nothing was upgraded, downgraded or
re-resolved to produce these files.

### Deliberately omitted

- `pip`, `setuptools`, `wheel` — OS/APT Python packages (`python3-pip`), not
  project dependencies, and `pip` appears twice in the snapshot with different
  versions for the system and `/usr/local` installs.
- `pip-tools`, `build`, `pyproject-hooks`, `tomli` — build tooling, installed
  before the constraints are consumed.
- `viki` — the project itself, installed from this tree with `-e`.
- `sam-2` — installed from the audited git commit pinned by `ARG SAM2_COMMIT`,
  not from an index; its provenance is that ARG, not a version pin.

### Torch/CUDA and the two `nvidia-*` sets

`torch==2.8.0` / `torchvision==0.23.0` keep their Dockerfile anchors, including
the `+cu128` local version from the PyTorch index. Those wheels require their
own compatible CUDA 12.8 runtime wheels, so `constraints-gpu.txt` pins
`nvidia-*-cu12` to the 12.8 set observed in the GPU environment
(`nvidia-cublas-cu12==12.8.4.1`, `nvidia-cudnn-cu12==9.10.2.21`, …). The runtime
image, whose ONNX Runtime block is not tied to Torch, carries the newer 12.9
set (`nvidia-cublas-cu12==12.9.2.10`, …). The two sets are different on purpose;
do not copy the runtime `nvidia-*` pins into the GPU stage.

### Explicit pyproject pins

`trimesh==4.7.4` and `pycollada==0.9.2` are the exact pins in `pyproject.toml`
and the intended runtime dependencies. The exact pins come from `pyproject.toml`
and the effective GPU environment (which contains both versions when user-site
packages are included); missing packages in an older runtime snapshot do not
redefine the intended dependencies. They are listed explicitly in both
constraint files so the pins survive independently of `pip-compile` and cannot
drift.

### Explicit exceptions kept visible

- `rtmlib` is installed `--no-deps` (it hard-depends on `opencv-python`, which
  fights `opencv-python-headless`); its real needs (`onnxruntime-gpu`, `tqdm`)
  are installed explicitly and constrained. The constraint file pins
  `rtmlib==0.0.16`, so the `--no-deps` install is still versioned.
- SAM 2 stays `--no-build-isolation --no-deps` from its audited commit.
- `experiments/requirements.txt` keeps its exact `mujoco`, `gymnasium` and
  `stable-baselines3` pins; the GPU constraints resolve its two range pins
  (`trimesh>=4.4`, `pycollada>=0.8`) to the audited versions.

## User-site isolation

`PYTHONNOUSERSITE=1` is set in the `base` image environment, so it applies to
every stage: packages must come from the image or the bind-mounted tree, and a
`pip install --user` in a container HOME can no longer shadow them. This does
not retroactively change existing image layers — it takes effect when an image
is rebuilt.

## Status

The constraints and the environment change were written but **not yet built**;
the supervising agent builds and validates the images after the M1.2 commit. The
verification recorded in
[`docs/2026-12-13-integration-execution.md`](../docs/2026-12-13-integration-execution.md)
therefore covers the compose configuration, a diff check and the pre-existing
cached `test` image only.
