# Building KUDA on Linux or WSL2

The tested machine uses Ubuntu 24.04 x86-64, Python 3.12, GCC/G++ 13, a TITAN V and an RTX 2080. All commands below run in Bash. In WSL2 use the Windows-provided NVIDIA driver interface and a checkout on the Linux filesystem. A native Linux driver should expose the same CUDA Driver API, but this release has only been measured on WSL2.

Use the [standalone Kepler guide](kepler.md) for sm_3x. The main build targets sm_70 and later.

## 1. Check the GPU and PyTorch

```bash
nvidia-smi
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
    x = torch.ones(32, 32, device=f"cuda:{i}", dtype=torch.float16)
    assert (x @ x)[0, 0].item() == 32
PY
```

If the GPU is invisible, fix driver exposure first. If PyTorch reports a missing kernel image, choose a CUDA-enabled build with the required architecture before testing KUDA. A CUDA version printed by `nvidia-smi` describes the driver interface. It does not identify the toolkit used to compile PyTorch or the libraries loaded by your program.

## 2. Choose a compiler

### An installed CUDA 12.9 toolkit

Make the toolkit's `nvcc` visible and point `CUDA_HOME` at the directory containing `bin/nvcc` and `include/cuda.h`. Use `--compiler nvcc` in step 4. The package builds a small C bridge with `gcc` and loads the driver dynamically. A normal CUDA 12.9 toolkit is sufficient for this path.

### The optional local compiler suite

Read [the component list](../toolchain/dependencies.json) and [third-party terms](sources.md). The installer uses a fresh user-owned prefix, requires Bash, GCC, G++, binutils, tar, xz, dpkg-deb and curl for downloads, and verifies its pinned archives. It does not update the driver.

```bash
python3 toolchain/install.py
source "$HOME/.local/opt/kuda-volta/env.sh"
kuda-check --list
kuda-check --all --full
```

Use `--offline` only when all pinned archives are already in the selected cache. For a separate build choose a new `--prefix`, then source the `env.sh` inside that directory. The optional PyTorch build below assumes the default prefix. The full self-test checks 86 named operator entry points on each supported GPU, compares ported kernels with an NVCC rebuild and exercises the driver bridge. These tests cover the original operator suite separately from the Python inference package.

| Command | Device side | Host side and final target |
| --- | --- | --- |
| `nvcc-volta` | NVIDIA NVCC 12.9.86 | CUDA 12.9.2, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_87` or `sm_89` |
| `kvcc` | Clang 23.1.8, selected CUDA 13.5.1 headers, CCCL 3.5, libdevice, PTX 8.8 | CUDA 12.9 assembler, headers and runtime, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_87` or `sm_89` |

`kvcc` uses explicit device and host include trees and an older PTX target. The Clang version used here identifies CUDA 13.2 as its latest known version. The suite exercises a selected feature set with 13.5.1 headers. Do not pass types with differing device/host layouts through the kernel ABI. Separate device linking, dynamic parallelism and the full NVCC option set are outside this experiment. See [the toolchain notes](../toolchain/README.md) and [NVIDIA's target support explanation](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/).

## 3. Optional PyTorch build from source

Skip this step if PyTorch already works on the target device. A full framework build needs substantial storage, memory and time. Start from a fresh Linux checkout in a path without spaces. Install the default KUDA suite above first. The recipe targets Ubuntu 24.04 and also checks for Git, Python 3.12 venv support, libpython3.12, libnuma1, libLLVM20 and the WSL driver. See [the exact recipe](../pytorch-volta/README.md) and [sources](../pytorch-volta/SOURCES.md).

```bash
(cd pytorch-volta && VOLTATORCH_JOBS=4 bash full-build.sh)
source "$HOME/.local/opt/pytorch-volta-2.16.0/env.sh"
python "$VOLTATORCH_HOME/tests/smoke.py"
```

For a second prefix with Volta, Turing, Ampere and Ada images, use a **separate, clean recipe directory** for the six-target CMake and ATen objects. Either build profile can use a non-default installation by exporting `VOLTATORCH_TOOLCHAIN` as an absolute path before the build.

```bash
(cd pytorch-volta && VOLTATORCH_TARGETS=all VOLTATORCH_JOBS=4 bash full-build.sh)
source "$HOME/.local/opt/pytorch-kuda-2.16.0/env.sh"
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list())'
```

Lower `VOLTATORCH_JOBS` on memory-constrained systems. The recipe produces a reference wheel and a hybrid build of [PyTorch v2.16.0](https://github.com/pytorch/pytorch/releases/tag/v2.16.0). The latter replaces 15 ATen activation translation units with `kvcc` objects and retains the NVCC baseline for other CUDA sources. The default profile builds native images for Volta and Turing. PyTorch reports CUDA 12.9. The source build retains memory-efficient attention and disables upstream FlashAttention. KUDA supplies a separate opt-in implementation. Compatibility with all Triton or Inductor workflows has not been established.

A second Linux x86-64 GPU host can run the exact six-target wheel pair without compiling PyTorch. Provide the matching Python 3.12 environment and CUDA 12.9 runtime libraries, and verify both wheel hashes against the build manifest. Expose one GPU. With the reference wheel installed, run `python pytorch-volta/device_evidence.py "$REFERENCE_WHEEL" --directory pair`. Close processes using that environment, install the hybrid wheel, then repeat with `"$HYBRID_WHEEL"` and the same directory. Use a fresh directory for each GPU.

The runner checks the loaded `libtorch_cuda.so` against the supplied wheel. It reports nonidentical tensor counts and peak absolute deviations by precision and operator. It saves a local reference snapshot and compares 396 output and gradient tensors across 192 cases. Only `pair/device.json` is intended for sharing. Keep the two wheels, cached tensors and host paths private. The offline [verifier](../benchmarks/verify_targets.py) checks a report named `torch-devices/sm_XX.json` against the wheel hashes and activation script in the matching build record.

### Restore a private wheel backup

Use a trusted source checkout with the [build record](../benchmarks/results/targets/torch.json) for that pair. Independent builds may have different hashes. With `WHEEL_BACKUP` set to the directory containing the two archived wheels, `python3 benchmarks/verify_targets.py --wheels "$WHEEL_BACKUP"` checks both files and the embedded CUDA libraries without installing packages or using a GPU. An archive from a different build needs its own matching records. The repository contains hashes only.

For a fresh compatible Ubuntu installation, complete the optional toolchain setup above. The steps below install the pinned dependencies and build the small `volta_ops` extension. They skip the PyTorch source checkout and multi-hour framework compilation. Dependency setup can require network access. Use a new installation prefix and run from the repository root.

```bash
export WHEEL_BACKUP="$(realpath -- "$WHEEL_BACKUP")"
(
  set -e
  python3 benchmarks/verify_targets.py --wheels "$WHEEL_BACKUP"
  export VOLTATORCH_TARGETS=all
  cd pytorch-volta
  source targets.sh
  test ! -e "$P"
  bash bootstrap.sh --deps-only
  for variant in multi multi.kv135; do
    file="torch-2.16.0+ku129.$variant-cp312-cp312-linux_x86_64.whl"
    install -m 600 "$WHEEL_BACKUP/$file" "$P/wheels/$file"
  done
  (cd "$P/wheels" && sha256sum torch-*.whl > SHA256SUMS)
  python3 ../benchmarks/verify_targets.py --wheels "$P/wheels"
  bash select.sh hybrid
  source "$P/env.sh"
  python "$P/tests/smoke.py"
)
```

### Use an isolated model environment

To use a separate package environment over that build, create a venv using the same Python minor version and expose the existing PyTorch site directory via a `.pth` file. This preserves the framework build's pinned dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python - <<'PY'
import os, site
from pathlib import Path
src = Path(os.environ["VOLTATORCH_HOME"]) / "venv/lib/python3.12/site-packages"
assert (src / "torch").is_dir()
(Path(site.getsitepackages()[0]) / "volta-torch.pth").write_text(str(src) + "\n")
PY
```

On subsequent shells source the framework's `env.sh`, then `.venv/bin/activate`. The runtime library paths set by the former are needed by the source build.

## 4. Install and build offline images

```bash
python -m pip install ".[models,gguf,media,test]"
python -m kuda.build --arch native --jobs 4
python -m kuda.doctor
python -m pytest -q tests
```

### Choosing a target

| Flag | Scope |
| --- | --- |
| `--arch native` | Detect supported visible devices through PyTorch. Fail if there are none. |
| `--arch 70,75` | Compile for the TITAN V and RTX 2080 used for development |
| `--arch ampere` | Compile sm_80, sm_86 and sm_87 without requiring an Ampere device |
| `--arch ada` | Compile native sm_89 for an [RTX 4090 check](../benchmarks/ADA.md) |
| `--arch all` | Compile all six targets. A single SM such as `--arch 86` also works. |

The [NVIDIA capability table](https://developer.nvidia.com/cuda/gpus) identifies which target matches a device. For example, the A100 uses sm_80, the RTX 3090 uses sm_86, Orin uses sm_87 and the RTX 4090 uses sm_89. A Linux x86-64 wheel or compiler installation cannot be copied directly to an Arm Jetson host. This release only checks the sm_87 device code offline.

```bash
python -m kuda.build --compiler nvcc --arch ampere --jobs 4
python benchmarks/verify_arch.py --arch ampere
# Run these two commands only on a machine with Ampere hardware.
python -m kuda.doctor --require ampere
python -m pytest -q tests
```

The verifier checks the exact source fingerprint, image digest, CUDA ELF target, kernel symbols and FP32-accumulating HMMA instructions at all five attention widths. On Ampere and Ada it requires the BF16 instruction variant as well. It checks FP16 HMMA instructions with FP32 accumulation in each of the 24 tiled [FA3](fa3.md) kernels, including the E4M3FN storage paths and benchmark controls. Compare [the saved reports](../benchmarks/results/targets) by target, symbols and opcodes. Paths and compiler options can affect binary digests. The hardware check compares dense and paged attention, first derivatives and W4/W6/W8 projections against FP32 references. Limit visibility to the tested GPUs before running the suite if other targets have no cached images.

Use `--arch 70` and expose the TITAN V alone with `CUDA_VISIBLE_DEVICES` for a single-card install. The default compiler is `nvcc-volta` when available, otherwise `nvcc`. The `bench` extra adds faster-whisper and CTranslate2 for comparisons. Build a wheel with `python -m pip wheel . --no-deps -w dist`. It contains the Python, C and CUDA sources for the inference package. The toolchain and PyTorch recipes live in the source checkout.

To compare the alternative compiler, keep its cache isolated. Run the build and the application with the same environment.

```bash
(
  export KUDA_CACHE="$HOME/.cache/kuda-volta/kvcc-kernels"
  python -m kuda.build --compiler kvcc --arch 70,75 --jobs 4
  python -m pytest -q tests
)
```

## Troubleshooting

- **No `cuda.h`**. Set `CUDA_HOME` or activate the local toolchain before building.
- **Missing or stale images**. Run `python -m kuda.build --arch 70,75 --force` after changing compilers. Restart long-running Python processes to release cached modules.
- **Graph capture errors**. Load the images with `kuda.preload("cuda:0")` before capturing external graphs. Use a private stream and a separate inference session per concurrent request. Start with `--no-graph` to isolate a problem.
- **Insufficient VRAM**. Lower the cache capacity, use a smaller checkpoint, use a more compact GGUF or split a compatible model across the two devices. The PyTorch allocation counter does not include every driver allocation.
- **Cache integrity**. Keep `KUDA_CACHE` private and on a trusted filesystem. Build products are executable code. SHA-256 checks detect stale or damaged files and provide no authentication against an attacker with write access to the cache.
