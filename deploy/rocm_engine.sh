#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Private, resumable source build for the tested ROCm text-only configuration.
set -euo pipefail
umask 077

if [[ $# != 2 || ! $1 =~ ^(fetch|configure|build|install|check)$ ]]; then
    echo "usage: bash deploy/rocm_engine.sh {fetch|configure|build|install|check} WORK" >&2
    exit 2
fi
: "${VIRTUAL_ENV:?Activate a dedicated ROCm Python environment first}"
mkdir -p -- "$2"
work=$(realpath -- "$2")
src="$work/packages/vllm-0.35.0"
build="$work/vbuild"
runtime="$work/runtime"
export ROCM_HOME=${ROCM_HOME:-/opt/rocm}
export VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1102 AMDGPU_TARGETS=gfx1102
export CMAKE_HIP_ARCHITECTURES=gfx1102 HIP_CLANG_PATH="$ROCM_HOME/llvm/bin" HIP_PATH="$ROCM_HOME"
export PATH="$HIP_CLANG_PATH:$VIRTUAL_ENV/bin:$PATH"
export CC=${CC:-/usr/bin/gcc} CXX=${CXX:-/usr/bin/g++}
export PYTHONNOUSERSITE=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
python -I -S - "$work" "$1" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen

packages = Path(sys.argv[1]) / "packages"
packages.mkdir(exist_ok=True)
archive = packages / "vllm-0.35.0.tar.gz"
src = packages / "vllm-0.35.0"
sha = "758a8282ddf63ef398bed8a94f4721f7030c97b87a9224ff3fae7039d83a538a"
if sys.argv[2] == "fetch" and not archive.exists():
    with urlopen("https://pypi.org/pypi/vllm/0.35.0/json", timeout=30) as response:
        data = json.load(response)
    item, = [x for x in data["urls"] if x["filename"] == archive.name
             and x["digests"]["sha256"] == sha]
    with tempfile.TemporaryDirectory(dir=packages) as temp:
        target = Path(temp) / archive.name
        with urlopen(item["url"], timeout=120) as response, target.open("xb") as dest:
            shutil.copyfileobj(response, dest)
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
            raise SystemExit("vLLM download digest mismatch")
        archive.hardlink_to(target)
if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
    raise SystemExit("Expected the pinned PyPI archive. Run fetch in a private work directory")
if sys.argv[2] == "fetch" and not src.exists():
    with tempfile.TemporaryDirectory(dir=packages) as temp:
        with tarfile.open(archive) as tar:
            tar.extractall(temp, filter="data")
        (Path(temp) / src.name).rename(src)
if not (src / "CMakeLists.txt").is_file():
    raise SystemExit("Missing vLLM source tree")
PY
if [[ $1 == fetch ]]; then
    printf 'Verified vLLM archive in %s/packages\n' "$work"
    exit 0
fi

python - <<'PY'
import os
import sys
import torch

if sys.prefix != os.environ["VIRTUAL_ENV"] or not torch.version.hip:
    raise SystemExit("Expected the active ROCm PyTorch virtual environment")
if any(name.startswith("HSA_OVERRIDE_GFX_VERSION") for name in os.environ):
    raise SystemExit("Remove architecture overrides first")
props = torch.cuda.get_device_properties(0)
if props.gcnArchName.split(":")[0] != "gfx1102" or props.warp_size != 32:
    raise SystemExit("Expected a visible gfx1102 wave32 device")
PY

case "$1" in
    configure)
        cmake -S "$src" -B "$build" -G Ninja \
            -DVLLM_TARGET_DEVICE=rocm -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX="$src" -DVLLM_PYTHON_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
            -DVLLM_PYTHON_PATH="$(python -c 'import sys;print(":".join(sys.path))')" \
            -DCMAKE_HIP_COMPILER="$HIP_CLANG_PATH/clang++" \
            -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_HOME" -DCMAKE_HIP_ARCHITECTURES=gfx1102 \
            -DGPU_TARGETS=gfx1102 -DAMDGPU_TARGETS=gfx1102 \
            -DROCM_PATH="$ROCM_HOME" -DCMAKE_PREFIX_PATH="$ROCM_HOME" \
            -DFETCHCONTENT_BASE_DIR="$work/vdeps" \
            '-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG' '-DCMAKE_HIP_FLAGS_RELEASE=-O2 -DNDEBUG'
        ;;
    build)
        nice -n 12 ninja -C "$build" -j "${MAX_JOBS:-2}"
        ;;
    install)
        cmake --install "$build" --prefix "$src"
        mkdir -p "$runtime"
        # Avoid exposing the source distribution's unrelated top-level packages.
        for name in vllm vllm.egg-info; do
            if [[ ! -e "$runtime/$name" ]]; then
                ln -s "$src/$name" "$runtime/$name"
            fi
            [[ "$runtime/$name" -ef "$src/$name" ]]
        done
        ;;
    check)
        export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
        python - <<'PY'
import importlib
import importlib.metadata
from pathlib import Path
import os
import torch
import vllm
from vllm.platforms import current_platform
from kuda.vllm_backend import KudaBackend

root = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0], "vllm").resolve()
if vllm.__version__ != "0.35.0" or Path(vllm.__file__).resolve().parent != root:
    raise SystemExit("Expected the private vLLM source build")
for name in ("_C", "_C_stable_libtorch", "_moe_C_stable_libtorch", "_rocm_C"):
    module = importlib.import_module("vllm." + name)
    if Path(module.__file__).resolve().parent != root:
        raise SystemExit("Extension outside the expected tree")
if not current_platform.is_rocm() or not KudaBackend.supports_compute_capability(
    current_platform.get_device_capability()
):
    raise SystemExit("vLLM did not recognize the supported ROCm target")
if not importlib.metadata.entry_points(group="vllm.general_plugins", name="kuda"):
    raise SystemExit("Install the KUDA wheel before starting workers")
print(vllm.__version__, torch.__version__, current_platform.get_device_name(0))
PY
        ;;
esac
