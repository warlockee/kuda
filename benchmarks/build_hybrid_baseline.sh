#!/bin/bash
# Usage: bash benchmarks/build_hybrid_baseline.sh /path/to/llama.cpp new-directory /path/to/cmake /path/to/ninja [70]
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$1")
build="$2"
cmake="$3"
ninja="$4"
sm="${5:-70}"
case "$sm" in
  70|75|80|86|87|89) ;;
  *) echo "Choose 70, 75, 80, 86, 87 or 89" >&2; exit 2 ;;
esac
pin=f48d38cc2985ac28cab5e6414623ddaedcee496d
mkdir "$build"
build=$(realpath "$build")
mkdir "$build"/{src,tmp,home}
git -C "$repo" archive --format=tar "$pin" | tar -xf - -C "$build/src"
cd "$build"
run() { env -i HOME="$build/home" TMPDIR="$build/tmp" PATH=/usr/bin:/bin LANG=C.UTF-8 "$@"; }
echo "Unmodified llama.cpp git archive $pin"
run /usr/bin/nvcc --version
run "$cmake" -S src -B build -G Ninja \
 -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_COMPILER=/usr/bin/gcc-12 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
 -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
 -DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED \
 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$sm-real" -DGGML_CUDA_NCCL=OFF \
 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DGGML_CCACHE=OFF \
 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF \
 -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
run /usr/bin/nice -n 12 "$cmake" --build build --target llama-simple -j 3
run /usr/bin/ldd build/bin/llama-simple

# The C++ harnesses link the clean upstream shared libraries.
run /usr/bin/env CXX=/usr/bin/g++-12 /bin/bash "$here/build_runner.sh" src build runner
run /usr/bin/env CXX=/usr/bin/g++-12 /bin/bash "$here/build_runner.sh" src build router --routes
run /usr/bin/python3 "$here/baseline_manifest.py" "$repo" "$build"
