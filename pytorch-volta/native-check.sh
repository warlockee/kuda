#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source paths.sh
pt="$PWD/pytorch"
lib="$pt/build/lib"
g++ -std=c++20 -O1 -I"$pt" -I"$pt/aten/src" -I"$pt/build" -I"$pt/build/aten/src" \
    -I"$pt/third_party/fmt/include" -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" \
    native-check.cpp -o native-check -L"$lib" -L"$CUDA_HOME/lib" -Wl,-rpath,"$lib" \
    -Wl,--no-as-needed -ltorch -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10 -lcudart -pthread
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./native-check

