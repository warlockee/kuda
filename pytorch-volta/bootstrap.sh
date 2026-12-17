#!/usr/bin/env bash
# Fresh checkout, local toolchain overlay and dedicated venv on WSL2 Ubuntu 24.04.
set -euo pipefail
export B="$(cd "$(dirname "$0")" && pwd -P)"
cd "$B"
export P="$HOME/.local/opt/pytorch-volta-2.15.0"
export GIT_TERMINAL_PROMPT=0 PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export KUDA_HOME="$HOME/.local/opt/kuda-volta"
unset PYTHONPATH
test -x "$KUDA_HOME/bin/kvcc" || { echo 'Install KUDA-Volta 1.0 first.' >&2; exit 1; }
[[ "$(uname -m)" = x86_64 ]]
python3 -c 'import sys; assert sys.version_info[:2] == (3,12)'
for tool in git curl dpkg-deb gcc g++ readelf sha256sum; do command -v "$tool"; done
for path in libLLVM.so.20.1 libnuma.so.1 libpython3.12.so.1; do test -e "/usr/lib/x86_64-linux-gnu/$path" || { echo "Missing system prerequisite $path" >&2; exit 1; }; done
if test -e "$P" && ! test -f "$P/.kv-recipe"; then
    echo "Existing installation at $P. Use a fresh user account or an empty prefix for a clean rebuild." >&2
    exit 1
fi
mkdir -p "$P/wheels"
touch "$P/.kv-recipe"
if [[ "${1-}" != --deps-only ]]; then
  if [[ ! -d pytorch/.git ]]; then
      git -c protocol.version=2 clone --depth 1 --branch v2.15.0 --single-branch https://github.com/pytorch/pytorch.git pytorch
  fi
  test "$(git -C pytorch rev-parse HEAD)" = 31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457
  git -C pytorch -c protocol.file.allow=never submodule update --init --recursive --jobs 8 --depth 1
  git -C pytorch diff --exit-code HEAD --ignore-submodules=none
fi
if [[ ! -x "$P/venv/bin/python" ]]; then python3 -m venv "$P/venv"; fi
source paths.sh
python debs.py
for lock in python.lock nvidia.lock; do
    opts=()
    if [[ "$lock" = nvidia.lock && -d "$B/wheels" ]]; then
        if python -m pip install --dry-run --ignore-installed --no-index --find-links "$B/wheels" --only-binary=:all: --require-hashes --no-deps -r "$lock" >/dev/null 2>&1; then
            opts+=(--no-index --find-links "$B/wheels")
        else
            opts+=(--find-links "$B/wheels")
        fi
    fi
    python -m pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes "${opts[@]}" -r "$lock"
done
python overlay.py
bash nvml.sh
python -m pip check
bash install-helpers.sh
bash addon/build.sh
echo "Dependency setup completed"

