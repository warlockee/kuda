#!/usr/bin/env bash
set -euo pipefail
export B="$(cd "$(dirname "$0")" && pwd -P)"
source "$B/config.sh"
export PYTORCH_BUILD_VERSION="$VOLTATORCH_VERSION.kv135"
export CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_PROJECT_torch_INCLUDE=$B/hybrid.cmake"
echo "Hybrid build started at $(date -u)"
git rev-parse HEAD
git diff --exit-code HEAD -- aten/src/ATen/native/cuda c10/util/C++17.h
python "$B/audit.py"
python -m build --wheel --no-isolation --outdir "$P/wheels" --verbose .
echo "Hybrid build finished at $(date -u)"
