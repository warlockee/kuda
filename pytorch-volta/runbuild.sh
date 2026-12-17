#!/usr/bin/env bash
set -euo pipefail
export B="$(cd "$(dirname "$0")" && pwd -P)"
source "$B/config.sh"
printf "Started UTC %s\n" "$(date -u)"
git rev-parse HEAD
command -v python cmake nvcc ninja
python -V
nvcc --version
cmake --version
python -m build --wheel --no-isolation --outdir "$P/wheels" --verbose .
printf 'Build finished UTC %s\n' "$(date -u)"
