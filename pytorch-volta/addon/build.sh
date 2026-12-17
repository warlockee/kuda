#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -n "$VIRTUAL_ENV"
test -f "$KUDA_HOME/lib/libkuda.so"
kvcc --version
kvcc --arch="${VOLTATORCH_TARGETS:-both}" -std=c++20 -O3 -fPIC -shared swiglu.cu -o libvolta_ops.so
"$CUDA_HOME/bin/cuobjdump" --list-elf libvolta_ops.so
dest="$(python -c 'import sysconfig;print(sysconfig.get_path("platlib"))')/volta_ops"
case "$dest" in
  "$VIRTUAL_ENV"/*) ;;
  *) echo 'Choose the private virtual environment first' >&2; exit 1 ;;
esac
mkdir -p "$dest"
install -m755 libvolta_ops.so "$dest/libvolta_ops.so"
install -m644 __init__.py "$dest/__init__.py"
printf '%s\n' "Installed $dest"
